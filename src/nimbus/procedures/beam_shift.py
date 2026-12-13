"""Beam-shift calibration and image-move solver.

``Illumination.Shift`` (wired via ``BeamShiftable``) is a backlash-free fine
field-of-view corrector: in STEM a static probe deflection translates the whole
FOV on the sample. Its native units are *not* image metres and its axes are
rotated/scaled relative to the image axes, so before it can apply a metric
correction we calibrate a 2x2 matrix

    M : shift-units -> image metres        (d_image_m = M @ shift_units)

by stepping each shift axis a known amount and measuring the resulting image
displacement with :func:`measure_actual_displacement`. To move the image by a
desired ``(dx, dy)`` metres we solve ``shift = M^-1 @ (dx, dy)``.

The per-axis step sizes must be found once by hand (they depend on the unknown
native unit scale) — ramp a step until the FOV moves a clear but in-frame
fraction, then pass those steps here. This module never guesses a step; it only
measures with the steps you give it, and always restores the starting shift.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..microscopes.capabilities import (
    BeamShiftable,
    STEMImager,
    require_capability,
)
from .stage_alignment import measure_actual_displacement


@dataclass(slots=True)
class BeamShiftCalibration:
    """Linear map between beam-shift units and image metres.

    ``matrix_m_per_unit`` (M) maps a shift-unit vector to the image
    displacement in metres it produces: ``d_m = M @ s``. ``inv_unit_per_m`` is
    ``M^-1`` — the shift needed to achieve a desired image move.
    """

    matrix_m_per_unit: np.ndarray       # 2x2, columns = (X-shift response, Y-shift response)
    inv_unit_per_m: np.ndarray          # 2x2, M^-1
    x_step: float                       # shift-units stepped on X during calibration
    y_step: float                       # shift-units stepped on Y
    x_response_m: tuple[float, float]   # (dx, dy) image metres from the X-axis step
    y_response_m: tuple[float, float]   # (dx, dy) image metres from the Y-axis step
    origin: tuple[float, float]         # beam-shift value calibration started from

    @property
    def units_per_metre(self) -> float:
        """Rough scalar: mean shift-units per image metre (‖M^-1‖ diagonal-ish)."""
        return float(np.mean(np.abs(np.diag(self.inv_unit_per_m))))


def calibrate_beam_shift(
    microscope,          # BeamShiftable & STEMImager
    *,
    dwell: float,
    shape: tuple[int, int],
    x_step: float,
    y_step: float,
    offset: tuple[float, float] = (0.0, 0.0),
    settle_s: float = 0.0,
    upsample_factor: int = 100,
    restore: bool = True,
) -> BeamShiftCalibration:
    """Measure the 2x2 shift-units -> image-metres matrix.

    For each shift axis: acquire a reference at the current shift, step that axis
    by the given amount, acquire again, cross-correlate to get the image
    displacement in metres, then restore. Both axes are referenced from the same
    origin. Returns a :class:`BeamShiftCalibration`.

    ``x_step`` / ``y_step`` are in native shift units and must be found by hand
    first (see the test notebook's ramp cell). Raises if the resulting matrix is
    singular (axes didn't move, or moved identically — usually the step was too
    small to correlate).
    """
    for cap, name in ((BeamShiftable, "BeamShiftable"), (STEMImager, "STEMImager")):
        if not isinstance(microscope, cap):
            raise TypeError(f"calibrate_beam_shift requires a {name} microscope.")
    require_capability(microscope, "beam_shift", "beam-shift calibration")

    bs0 = microscope.get_beam_shift()
    ox, oy = float(bs0["X"]), float(bs0["Y"])

    def _response(step_x: float, step_y: float) -> tuple[float, float]:
        ref = microscope.acquire_haadf(dwell, shape, offset)
        microscope.set_beam_shift(ox + step_x, oy + step_y)
        if settle_s > 0:
            time.sleep(float(settle_s))
        dx_m, dy_m, _ = measure_actual_displacement(
            microscope,
            reference=ref,
            dwell=dwell,
            shape=shape,
            offset=offset,
            upsample_factor=upsample_factor,
        )
        microscope.set_beam_shift(ox, oy)  # restore before the next axis
        if settle_s > 0:
            time.sleep(float(settle_s))
        return float(dx_m), float(dy_m)

    x_resp = _response(x_step, 0.0)
    y_resp = _response(0.0, y_step)

    # Columns are the metric image response per unit of each shift axis.
    M = np.array(
        [
            [x_resp[0] / x_step, y_resp[0] / y_step],
            [x_resp[1] / x_step, y_resp[1] / y_step],
        ],
        dtype=float,
    )
    det = float(np.linalg.det(M))
    if abs(det) < 1e-30:
        raise ValueError(
            "Beam-shift calibration matrix is singular — the two axes produced "
            "no/identical image motion. Increase the step size (the FOV must "
            "move a clear, in-frame amount)."
        )
    Minv = np.linalg.inv(M)

    if restore:
        microscope.set_beam_shift(ox, oy)

    return BeamShiftCalibration(
        matrix_m_per_unit=M,
        inv_unit_per_m=Minv,
        x_step=float(x_step),
        y_step=float(y_step),
        x_response_m=x_resp,
        y_response_m=y_resp,
        origin=(ox, oy),
    )


def beam_shift_for_measured_displacement(
    calib: BeamShiftCalibration, dx_m: float, dy_m: float
) -> tuple[float, float]:
    """Shift-unit vector whose motion *adds* ``(dx_m, dy_m)`` metres to what
    :func:`measure_actual_displacement` reports (``s = M^-1 @ d``).

    Sign note: ``M`` is calibrated in the ``measure_actual_displacement`` frame,
    which reports the negative of the physical content motion. Because
    calibration and residual measurement use that *same* function, the sign is
    consistent — to cancel a residual you request its negative (see
    :func:`null_residual`), and you never have to reason about the absolute
    direction of the beam deflection.
    """
    s = calib.inv_unit_per_m @ np.array([float(dx_m), float(dy_m)])
    return float(s[0]), float(s[1])


def null_residual(
    microscope, calib: BeamShiftCalibration, residual_dx_m: float, residual_dy_m: float
) -> dict[str, float]:
    """Beam-shift to cancel a residual measured by ``measure_actual_displacement``.

    Given a residual ``r`` measured at the current beam shift, applies
    ``Δs = -M^-1 @ r`` so a subsequent measurement reads ~0. This is the fine
    corrector the tilt loop calls after pre-positioning the stage. Returns the
    new beam-shift vector.
    """
    if not isinstance(microscope, BeamShiftable):
        raise TypeError("null_residual requires a BeamShiftable microscope.")
    require_capability(microscope, "beam_shift", "beam-shift correction")

    sx, sy = beam_shift_for_measured_displacement(
        calib, residual_dx_m, residual_dy_m
    )
    return microscope.add_beam_shift(-sx, -sy)
