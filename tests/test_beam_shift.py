"""Beam-shift calibration + correction (synthetic; the mock doesn't couple
image content to beam shift, so we use a shift-injecting fixture)."""
from __future__ import annotations

import numpy as np
import pytest

ndshift = pytest.importorskip("scipy.ndimage", reason="the `analysis` extra").shift

from nimbus.microscopes.capabilities import CapabilityUnavailableError
from nimbus.microscopes.types import HAADFFrame
from nimbus.procedures.beam_shift import (
    beam_shift_for_measured_displacement,
    calibrate_beam_shift,
    null_residual,
)

PX = 1e-9
M_TRUE = np.array([[30e-9, -8e-9], [6e-9, 25e-9]])  # metres physical content move per unit


class _ShiftFixture:
    def __init__(self):
        self.scene = np.random.default_rng(3).standard_normal((256, 256))
        self.sx = 0.0
        self.sy = 0.0

    def get_beam_shift(self):
        return {"X": self.sx, "Y": self.sy}

    def set_beam_shift(self, x, y):
        self.sx = float(x)
        self.sy = float(y)
        return self.get_beam_shift()

    def add_beam_shift(self, dx, dy):
        return self.set_beam_shift(self.sx + dx, self.sy + dy)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0)):
        d = M_TRUE @ np.array([self.sx, self.sy])
        return HAADFFrame(
            image=ndshift(self.scene, shift=(d[1] / PX, d[0] / PX), order=1, mode="nearest"),
            pixel_size_m=PX,
            unit="m",
        )


def _measure_sim(s):
    """What measure_actual_displacement reports at shift s (negative of content)."""
    d = -(M_TRUE @ np.array(s))
    return float(d[0]), float(d[1])


def test_calibration_recovers_matrix_and_restores_origin():
    m = _ShiftFixture()
    cal = calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1.0, y_step=1.0)
    # measure frame is the negative of physical content move
    assert np.allclose(cal.matrix_m_per_unit, -M_TRUE, atol=1e-9)
    assert m.get_beam_shift() == {"X": 0.0, "Y": 0.0}


def test_singular_calibration_raises():
    m = _ShiftFixture()
    with pytest.raises(ValueError, match="singular"):
        # zero step -> no motion -> singular
        calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1.0, y_step=1e-18)


def test_null_residual_cancels_measured_residual():
    m = _ShiftFixture()
    cal = calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1.0, y_step=1.0)
    r = _measure_sim((0.3, -0.2))  # a pretend drift, measured
    null_residual(m, cal, r[0], r[1])
    after = _measure_sim((m.sx, m.sy))
    assert np.allclose(np.array(after) + np.array(r), 0.0, atol=1e-12)


def test_shift_for_measured_displacement_roundtrip():
    m = _ShiftFixture()
    cal = calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1.0, y_step=1.0)
    want = (40e-9, -15e-9)
    s = beam_shift_for_measured_displacement(cal, *want)
    assert np.allclose(_measure_sim(s), want, atol=1e-12)


class _ImagerOnly:
    def __init__(self):
        self.calls = []

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0)):
        self.calls.append("acquire_haadf")
        return HAADFFrame(image=np.zeros((8, 8)), pixel_size_m=PX, unit="m")


class _ShifterOnly:
    def __init__(self):
        self.calls = []

    def get_beam_shift(self):
        self.calls.append("get_beam_shift")
        return {"X": 0.0, "Y": 0.0}

    def set_beam_shift(self, x, y):
        self.calls.append("set_beam_shift")
        return {"X": x, "Y": y}

    def add_beam_shift(self, dx, dy):
        self.calls.append("add_beam_shift")
        return {"X": dx, "Y": dy}


class _DeclinesBeamShift(_ShiftFixture):
    declared_capabilities = {"beam_shift": False}


def _calibration():
    return calibrate_beam_shift(
        _ShiftFixture(), dwell=1e-6, shape=(256, 256), x_step=1.0, y_step=1.0
    )


def test_calibration_refuses_a_microscope_that_cannot_shift_the_beam():
    m = _ImagerOnly()
    with pytest.raises(TypeError, match="BeamShiftable"):
        calibrate_beam_shift(m, dwell=1e-6, shape=(8, 8), x_step=1.0, y_step=1.0)
    assert m.calls == [], "reached the instrument"


def test_calibration_refuses_a_microscope_that_cannot_image():
    m = _ShifterOnly()
    with pytest.raises(TypeError, match="STEMImager"):
        calibrate_beam_shift(m, dwell=1e-6, shape=(8, 8), x_step=1.0, y_step=1.0)
    assert m.calls == [], "reached the instrument"


def test_null_residual_refuses_a_microscope_that_cannot_shift_the_beam():
    cal = _calibration()
    m = _ImagerOnly()
    with pytest.raises(TypeError, match="BeamShiftable"):
        null_residual(m, cal, 1e-9, 1e-9)
    assert m.calls == [], "reached the instrument"


def test_a_bare_object_is_refused_by_name():
    with pytest.raises(TypeError, match="calibrate_beam_shift requires"):
        calibrate_beam_shift(object(), dwell=1e-6, shape=(8, 8), x_step=1.0, y_step=1.0)
    with pytest.raises(TypeError, match="null_residual requires"):
        null_residual(object(), _calibration(), 0.0, 0.0)


def test_a_declared_absence_of_beam_shift_refuses_before_calibrating():
    m = _DeclinesBeamShift()
    with pytest.raises(CapabilityUnavailableError, match="beam_shift"):
        calibrate_beam_shift(m, dwell=1e-6, shape=(64, 64), x_step=1.0, y_step=1.0)
    assert (m.sx, m.sy) == (0.0, 0.0), "the beam was moved"


def test_a_declared_absence_of_beam_shift_refuses_a_correction():
    cal = _calibration()
    m = _DeclinesBeamShift()
    with pytest.raises(CapabilityUnavailableError, match="beam_shift"):
        null_residual(m, cal, 1e-9, 1e-9)
    assert (m.sx, m.sy) == (0.0, 0.0), "the beam was moved"


def test_an_instrument_that_declares_nothing_is_not_blocked():
    m = _ShiftFixture()
    assert not hasattr(m, "declared_capabilities")
    cal = calibrate_beam_shift(
        m, dwell=1e-6, shape=(256, 256), x_step=1.0, y_step=1.0
    )
    assert null_residual(m, cal, 1e-9, 1e-9) == m.get_beam_shift()
