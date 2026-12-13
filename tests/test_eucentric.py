"""Eucentric-height secant search against a synthetic scope whose feature moves
under tilt per y(alpha) = v*cos(alpha) - h*sin(alpha), h = z - z_euc."""
from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.types import HAADFFrame, StagePosition
from nimbus.procedures.eucentric import (
    EucentricOutOfFrame,
    find_eucentric_height,
    measure_tilt_displacement,
)

PX = 1e-9  # 1 nm/px


class _EucentricScene:
    """Tilt axis along image rows (x); perpendicular = columns (y)."""

    def __init__(self, z_euc, z_start, shape=(256, 256), v=0.0, sigma_px=6.0):
        self._pos = StagePosition(0.0, 0.0, float(z_start), 0.0, 0.0)
        self.z_euc = float(z_euc)
        self.v = float(v)
        self.sigma = sigma_px
        self._rng = np.random.default_rng(3)

    def get_stage_position(self):
        return self._pos

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        s = self._pos
        self._pos = StagePosition(s.x + dx, s.y + dy, s.z + dz, s.alpha + da, s.beta + db)
        return self._pos

    def change_defocus(self, df):  # for the pre-flight bookmark read
        return 0.0

    def set_stem_magnification(self, mag):
        self.mag = float(mag)
        self.mag_calls = getattr(self, "mag_calls", [])
        self.mag_calls.append(float(mag))
        return float(mag)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0)):
        rows, cols = int(shape[0]), int(shape[1])
        a = self._pos.alpha
        h = self._pos.z - self.z_euc
        y_img = self.v * np.cos(a) - h * np.sin(a)
        c0 = cols / 2 + y_img / PX
        r0 = rows / 2
        yy, xx = np.mgrid[0:rows, 0:cols]
        img = np.exp(-((xx - c0) ** 2 + (yy - r0) ** 2) / (2 * self.sigma ** 2))
        img = img + 0.02 * self._rng.standard_normal((rows, cols))
        return HAADFFrame(image=img.astype(np.float32), pixel_size_m=PX, unit="m")


_KW = dict(dwell=1e-6, shape=(256, 256), settle_seconds=0.0,
           alpha_backlash_deg=0.0, z_backlash=0.0)


def test_find_eucentric_converges_to_true_height():
    mic = _EucentricScene(z_euc=1200e-9, z_start=900e-9)
    res = find_eucentric_height(
        mic, half_ranges_deg=(3.0, 10.0), z_probe=150e-9, tol_m=10e-9,
        verbose=False, **_KW,
    )
    assert abs(res.z_final - 1200e-9) < 25e-9
    assert res.converged
    # image scale == stage scale in the mock -> ratio ~1
    assert 0.7 < res.sensitivity_ratio < 1.4
    # ends physically at the found Z
    assert abs(mic.get_stage_position().z - res.z_final) < 1e-12


def test_displacement_is_linear_in_z_and_zero_at_eucentric():
    mic = _EucentricScene(z_euc=1000e-9, z_start=1000e-9)
    m_at_euc = measure_tilt_displacement(mic, half_range_rad=np.deg2rad(8), dwell=1e-6,
                                         shape=(256, 256), settle_seconds=0.0)
    assert m_at_euc.magnitude_m < 5e-9  # centred at eucentric -> ~no motion
    # move 200 nm off and the shift should scale with |Δsin| * offset
    mic.move_stage_by(dz=200e-9)
    m_off = measure_tilt_displacement(mic, half_range_rad=np.deg2rad(8), dwell=1e-6,
                                      shape=(256, 256), settle_seconds=0.0)
    expected = 200e-9 * abs(m_off.delta_sin)
    assert np.isclose(m_off.magnitude_m, expected, rtol=0.1)
    assert np.isclose(m_off.height_error_m, 200e-9, rtol=0.1)


def test_apply_false_restores_starting_z():
    mic = _EucentricScene(z_euc=1200e-9, z_start=900e-9)
    res = find_eucentric_height(
        mic, half_ranges_deg=(3.0,), z_probe=150e-9, apply=False, verbose=False, **_KW,
    )
    assert abs(mic.get_stage_position().z - 900e-9) < 1e-12
    assert res.z_final == 900e-9


def test_out_of_frame_raises_and_restores_z():
    mic = _EucentricScene(z_euc=5000e-9, z_start=0.0)  # 5 µm off eucentric
    with pytest.raises(EucentricOutOfFrame):
        find_eucentric_height(
            mic, half_ranges_deg=(20.0,), z_probe=150e-9, verbose=False, **_KW,
        )
    assert abs(mic.get_stage_position().z - 0.0) < 1e-12


def test_magnification_set_low_then_restored_on_success():
    mic = _EucentricScene(z_euc=1200e-9, z_start=900e-9)
    find_eucentric_height(
        mic, half_ranges_deg=(3.0,), z_probe=150e-9, tol_m=10e-9,
        magnification=2500.0, restore_magnification=10000.0, mag_settle_seconds=0.0,
        verbose=False, **_KW,
    )
    assert mic.mag_calls[0] == 2500.0     # search mag set first
    assert mic.mag_calls[-1] == 10000.0   # working mag restored last
    assert mic.mag == 10000.0


def test_magnification_left_low_on_out_of_frame():
    mic = _EucentricScene(z_euc=5000e-9, z_start=0.0)
    with pytest.raises(EucentricOutOfFrame):
        find_eucentric_height(
            mic, half_ranges_deg=(20.0,), z_probe=150e-9,
            magnification=2500.0, restore_magnification=10000.0, mag_settle_seconds=0.0,
            verbose=False, **_KW,
        )
    assert mic.mag == 2500.0  # NOT restored on abort — big FOV aids recovery


def test_magnification_requires_capable_microscope():
    class _NoMag(_EucentricScene):
        set_stem_magnification = None  # shadow the method -> hasattr False path

    mic = _NoMag(z_euc=1200e-9, z_start=1200e-9)
    with pytest.raises(TypeError, match="set_stem_magnification"):
        find_eucentric_height(mic, half_ranges_deg=(3.0,), magnification=2500.0,
                              verbose=False, **_KW)


def test_tiny_z_probe_reports_no_sensitivity():
    mic = _EucentricScene(z_euc=1200e-9, z_start=900e-9)
    with pytest.raises(EucentricOutOfFrame, match="sensitivity|px"):
        # 1 pm probe moves the image < 3 px -> unusable
        find_eucentric_height(
            mic, half_ranges_deg=(3.0,), z_probe=1e-12, verbose=False, **_KW,
        )
    assert abs(mic.get_stage_position().z - 900e-9) < 1e-12
