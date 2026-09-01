"""Cross-correlation stage alignment.

Closes the loop on stage moves with backlash: acquire HAADF before and
after a commanded delta, phase-correlate to find the *actual* displacement,
optionally issue corrective moves until the residual is below a tolerance.

This is the real fix for the stage-backlash residual observed during the
PR 2 smoke test (a 100 nm out-and-back move left a measurable residual
even at slow speeds via ``GotoWithSpeed``). It's also a dependency for
the tomography experiment — a tilt move that physically displaces the
field of view by a few hundred nm needs to be corrected before each
acquisition.

Implementation note: ``skimage.registration.phase_cross_correlation``
gives sub-pixel shift estimates via upsampled FFT. The shift returned is
``(row_shift, col_shift)`` of the target relative to the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._optional import missing
from ..microscopes.capabilities import STEMImager, Tiltable
from ..microscopes.types import HAADFFrame

try:
    from skimage.registration import phase_cross_correlation
except ImportError as exc:  # pragma: no cover - covered by a sys.modules test
    raise missing("Stage alignment", exc) from exc


@dataclass(slots=True)
class AlignmentResult:
    """Result of a single align_to_reference pass."""

    reference_frame: HAADFFrame
    final_frame: HAADFFrame
    measured_shift_m: tuple[float, float]  # (dx, dy) in metres
    measured_shift_px: tuple[float, float]
    corrective_moves: int
    residual_shift_m: tuple[float, float]


def align_to_reference(
    microscope: STEMImager,
    *,
    reference: HAADFFrame,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    tolerance_m: float = 5e-9,
    max_corrections: int = 3,
    upsample_factor: int = 100,
    speed: float | None = None,
) -> AlignmentResult:
    """Correlate a fresh HAADF against ``reference`` and issue corrective
    XY stage moves until the residual is below ``tolerance_m`` or
    ``max_corrections`` is reached.

    Use this *after* a deliberate stage move (e.g. a tilt step) to bring
    the field of view back into alignment with the pre-move reference.
    """
    if not isinstance(microscope, Tiltable):
        raise TypeError(
            "align_to_reference requires a microscope supporting Tiltable "
            "(move_stage_by + get_stage_position)."
        )

    cumulative_dx_m = 0.0
    cumulative_dy_m = 0.0
    final = microscope.acquire_haadf(dwell, shape, offset)

    for iteration in range(max_corrections + 1):
        shift_px, _error, _phase = phase_cross_correlation(
            reference.image,
            final.image,
            upsample_factor=upsample_factor,
        )
        row_shift, col_shift = float(shift_px[0]), float(shift_px[1])
        # phase_cross_correlation returns shift such that target shifted by
        # -shift aligns with reference. To bring `final` back to where
        # `reference` was, move the stage by -shift in image axes.
        dx_m = -col_shift * final.pixel_size_m
        dy_m = -row_shift * final.pixel_size_m
        residual_norm = float(np.hypot(dx_m, dy_m))

        if residual_norm < tolerance_m or iteration == max_corrections:
            measured_dx_total = -cumulative_dx_m
            measured_dy_total = -cumulative_dy_m
            return AlignmentResult(
                reference_frame=reference,
                final_frame=final,
                measured_shift_m=(measured_dx_total, measured_dy_total),
                measured_shift_px=(
                    measured_dx_total / final.pixel_size_m,
                    measured_dy_total / final.pixel_size_m,
                ),
                corrective_moves=iteration,
                residual_shift_m=(dx_m, dy_m),
            )

        microscope.move_stage_by(dx=dx_m, dy=dy_m, speed=speed)
        cumulative_dx_m += dx_m
        cumulative_dy_m += dy_m
        final = microscope.acquire_haadf(dwell, shape, offset)

    raise RuntimeError("unreachable")


def measure_actual_displacement(
    microscope: STEMImager,
    *,
    reference: HAADFFrame,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    upsample_factor: int = 100,
) -> tuple[float, float, HAADFFrame]:
    """Measure how far the field of view actually moved between ``reference``
    and now. No corrective moves issued — pure measurement.

    Returns ``(dx_m, dy_m, target_frame)`` where ``(dx_m, dy_m)`` is the
    displacement of the target relative to the reference, in metres.
    """
    target = microscope.acquire_haadf(dwell, shape, offset)
    dx_m, dy_m = displacement_between(
        reference, target, upsample_factor=upsample_factor
    )
    return dx_m, dy_m, target


def displacement_between(
    reference: HAADFFrame,
    target: HAADFFrame,
    *,
    upsample_factor: int = 100,
) -> tuple[float, float]:
    """Sub-pixel displacement of ``target`` relative to ``reference``,
    as ``(dx, dy)`` in metres of the target's pixel size.

    The single place the project turns a correlation into metres: the
    beam-shift calibration measures through it and the ROI alignment
    corrects through it, so their sign conventions cannot diverge.
    """
    shift_px, _error, _phase = phase_cross_correlation(
        reference.image, target.image, upsample_factor=upsample_factor
    )
    row_shift, col_shift = float(shift_px[0]), float(shift_px[1])
    return col_shift * target.pixel_size_m, row_shift * target.pixel_size_m
