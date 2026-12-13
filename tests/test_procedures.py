"""Tests for the procedures layer: grid_scan, stage_alignment."""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.types import HAADFFrame
from nimbus.procedures.grid_scan import GridScanResult, haadf_grid_scan
from nimbus.procedures.stage_alignment import (
    align_to_reference,
    measure_actual_displacement,
)


# --- grid_scan -----------------------------------------------------------


def test_grid_scan_produces_correct_mosaic_shape():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    bounds = ((-1e-6, 1e-6), (-1e-6, 1e-6))
    result = haadf_grid_scan(
        mic,
        dwell=1e-6,
        shape=(32, 32),
        bounds=bounds,
        n_tiles_x=3,
        n_tiles_y=2,
        wait_after_move=0.0,
        return_to_start=True,
    )
    assert isinstance(result, GridScanResult)
    assert result.mosaic.shape == (2 * 32, 3 * 32)
    assert result.pixel_size_m == 1e-9  # MockMicroscope's HAADFFrame pixel_size_m


def test_grid_scan_returns_stage_to_start():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    initial = mic.get_stage_position()
    haadf_grid_scan(
        mic,
        dwell=1e-6,
        shape=(16, 16),
        bounds=((-5e-7, 5e-7), (-5e-7, 5e-7)),
        n_tiles_x=2,
        n_tiles_y=2,
        wait_after_move=0.0,
        return_to_start=True,
    )
    final = mic.get_stage_position()
    assert final.x == pytest.approx(initial.x, abs=1e-12)
    assert final.y == pytest.approx(initial.y, abs=1e-12)


# --- stage_alignment -----------------------------------------------------


def _make_shifted_frame(reference: HAADFFrame, dy_px: int, dx_px: int) -> HAADFFrame:
    """Synthesise a HAADFFrame that's `reference` rolled by (dy_px, dx_px)."""
    img = np.roll(reference.image, shift=(dy_px, dx_px), axis=(0, 1))
    return HAADFFrame(image=img, pixel_size_m=reference.pixel_size_m, unit=reference.unit)


class _ShiftedMicroscope:
    """Test microscope: each acquire_haadf returns a `roll`-shifted copy of
    a built-in test image, simulating a stage move with backlash.
    """

    def __init__(self, true_image: np.ndarray, pixel_size_m: float):
        self._image = true_image
        self._pixel = pixel_size_m
        self._dx_total_m = 0.0
        self._dy_total_m = 0.0
        # "true displacement" the stage has actually undergone — initially 0.
        self._actual_dx_m = 0.0
        self._actual_dy_m = 0.0
        # apparent feature position (origin) — what acquire_haadf will return
        self.calls: list = []

    def get_stage_position(self):
        from nimbus.microscopes.types import StagePosition
        return StagePosition(self._dx_total_m, self._dy_total_m, 0.0, 0.0, 0.0)

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self.calls.append(("move", dx, dy, speed))
        self._dx_total_m += dx
        self._dy_total_m += dy
        # 5% backlash: actual motion lags commanded by 5%
        self._actual_dx_m += dx * 0.95
        self._actual_dy_m += dy * 0.95
        from nimbus.microscopes.types import StagePosition
        return StagePosition(self._dx_total_m, self._dy_total_m, 0.0, 0.0, 0.0)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        # Image content shifts opposite to stage motion: when the stage
        # moves the sample +dx, the feature appears at -dx in the image.
        dx_px = int(round(-self._actual_dx_m / self._pixel))
        dy_px = int(round(-self._actual_dy_m / self._pixel))
        rolled = np.roll(self._image, shift=(dy_px, dx_px), axis=(0, 1))
        return HAADFFrame(image=rolled, pixel_size_m=self._pixel, unit="m")


def _make_test_image(size=128, rng=None):
    rng = rng or np.random.default_rng(0)
    # An image with strong correlation features — Gaussian blobs on noise.
    img = rng.normal(0, 0.05, size=(size, size))
    for _ in range(8):
        y, x = rng.integers(20, size - 20, size=2)
        yy, xx = np.indices(img.shape)
        img += 1.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 5**2))
    return img.astype(np.float32)


def test_measure_actual_displacement_recovers_shift():
    img = _make_test_image()
    pixel_size = 1e-9
    mic = _ShiftedMicroscope(img, pixel_size)
    # Take reference at initial (zero) stage position.
    reference = mic.acquire_haadf(1e-6, (128, 128))
    # Move stage; mic applies 5% backlash.
    commanded_dx_m = 20e-9
    mic.move_stage_by(dx=commanded_dx_m)
    actual_dx_m, actual_dy_m, _target = measure_actual_displacement(
        mic, reference=reference, dwell=1e-6, shape=(128, 128)
    )
    # Image-content shift is +(commanded - backlash) in the opposite sign
    # of the stage move. measure_actual_displacement returns the image
    # shift sign; expected magnitude is ~ 0.95 * 20 nm = 19 nm.
    assert abs(abs(actual_dx_m) - 19e-9) < 2e-9
    assert abs(actual_dy_m) < 2e-9


def test_align_to_reference_converges():
    img = _make_test_image()
    pixel_size = 1e-9
    mic = _ShiftedMicroscope(img, pixel_size)
    reference = mic.acquire_haadf(1e-6, (128, 128))
    # Stage move with backlash.
    mic.move_stage_by(dx=30e-9, dy=15e-9)
    # Align back to reference. Should converge within ~1 nm.
    result = align_to_reference(
        mic,
        reference=reference,
        dwell=1e-6,
        shape=(128, 128),
        tolerance_m=2e-9,
        max_corrections=5,
    )
    residual = np.hypot(*result.residual_shift_m)
    assert residual < 2e-9
    assert result.corrective_moves <= 5
