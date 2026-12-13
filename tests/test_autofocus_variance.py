"""Two-stage variance autofocus (synthetic focusable — the mock doesn't couple
defocus to image sharpness)."""
from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.capabilities import CapabilityUnavailableError
from nimbus.microscopes.types import HAADFFrame
from nimbus.procedures.autofocus import AutofocusResult, autofocus_variance


class _SynthFocusable:
    def __init__(self, true_focus, start=0.0):
        self.true = true_focus
        self.df = start
        self.n_acq = 0

    def change_defocus(self, d):
        self.df += d
        return self.df

    def set_defocus(self, d):
        self.df = float(d)
        return self.df

    def get_defocus(self):
        return self.df

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0)):
        self.n_acq += 1
        sharp = np.exp(-((self.df - self.true) / 40e-9) ** 2)
        rng = np.random.default_rng(0)
        img = np.ones(shape) * 10.0 + sharp * 50.0 * rng.standard_normal(shape)
        return HAADFFrame(image=img.astype(float), pixel_size_m=1e-10, unit="m")


@pytest.mark.parametrize("true_focus", [0.0, 60e-9, -80e-9])
def test_autofocus_localises_peak_within_fine_step(true_focus):
    m = _SynthFocusable(true_focus=true_focus, start=0.0)
    r = autofocus_variance(m, dwell=3.75e-7, shape=(64, 64),
                           coarse_half_range=200e-9, coarse_step=25e-9, fine_step=5e-9)
    assert isinstance(r, AutofocusResult)
    assert abs(r.best_defocus - true_focus) <= 5e-9
    assert np.isclose(m.df, r.best_defocus)  # scope left at best focus


def test_coarse_range_over_cap_raises():
    m = _SynthFocusable(true_focus=0.0)
    with pytest.raises(ValueError, match="safety cap"):
        autofocus_variance(m, dwell=1e-7, shape=(32, 32), coarse_half_range=500e-9)


class _DeclinesDefocus(_SynthFocusable):
    declared_capabilities = {"defocus": False}


def test_variance_autofocus_refuses_a_microscope_that_cannot_focus():
    with pytest.raises(TypeError, match="autofocus_variance requires"):
        autofocus_variance(object(), dwell=1e-7, shape=(32, 32))


def test_a_declared_absence_of_defocus_refuses_the_variance_sweep():
    m = _DeclinesDefocus(true_focus=0.0, start=7e-9)
    with pytest.raises(CapabilityUnavailableError, match="defocus"):
        autofocus_variance(m, dwell=1e-7, shape=(32, 32))
    assert m.n_acq == 0, "reached the instrument"
    assert m.df == 7e-9, "the lens was driven"
