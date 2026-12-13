import numpy as np
import pytest

from nimbus.microscopes.capabilities import CapabilityUnavailableError
from nimbus.microscopes.mock import MockMicroscope
from nimbus.procedures.autofocus import (
    bayesian_optimisation,
    evaluate_focus_quality,
)


def test_autofocus_converges_on_mock_focus_curve():
    """The mock's HAADF image variance peaks at FOCUS_OPTIMUM. The
    Bayesian-optimisation autofocus should land within a few FOCUS_SIGMA."""
    mic = MockMicroscope(rng=np.random.default_rng(42))
    best = bayesian_optimisation(
        mic,
        dwell=1e-6,
        shape=(64, 64),
        offset=(0.0, 0.0),
        bounds=(-1e-6, 1e-6),
        num_iterations=20,
        rng=np.random.default_rng(42),
    )
    assert abs(best - mic.FOCUS_OPTIMUM) < 5 * mic.FOCUS_SIGMA


def test_autofocus_drives_microscope_through_capability_surface():
    """Sanity: autofocus calls set_defocus and acquire_haadf — nothing else."""
    mic = MockMicroscope(rng=np.random.default_rng(0))
    bayesian_optimisation(
        mic,
        dwell=1e-6,
        shape=(32, 32),
        offset=(0.0, 0.0),
        bounds=(-1e-6, 1e-6),
        num_iterations=4,
        rng=np.random.default_rng(0),
    )
    call_names = {name for name, _ in mic.calls}
    assert call_names <= {"set_defocus", "acquire_haadf"}
    assert "set_defocus" in call_names
    assert "acquire_haadf" in call_names


def test_autofocus_respects_bounds():
    mic = MockMicroscope(rng=np.random.default_rng(1))
    bounds = (-3e-7, 3e-7)
    bayesian_optimisation(
        mic,
        dwell=1e-6,
        shape=(32, 32),
        offset=(0.0, 0.0),
        bounds=bounds,
        num_iterations=8,
        rng=np.random.default_rng(1),
    )
    defocus_values = [
        kw["df_m"] for name, kw in mic.calls if name == "set_defocus"
    ]
    assert all(bounds[0] <= v <= bounds[1] for v in defocus_values)


class _ImagerOnly:
    def __init__(self):
        self.calls = []

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0)):
        self.calls.append("acquire_haadf")
        raise AssertionError("the microscope should not have been touched")


class _FocusOnly:
    def __init__(self):
        self.calls = []

    def set_defocus(self, df_m):
        self.calls.append("set_defocus")
        return df_m

    def change_defocus(self, df_m):
        self.calls.append("change_defocus")
        return df_m

    def get_defocus(self):
        self.calls.append("get_defocus")
        return 0.0


class _DeclinesDefocus(MockMicroscope):
    declared_capabilities = {"defocus": False}


def test_autofocus_refuses_a_microscope_that_cannot_focus():
    m = _ImagerOnly()
    with pytest.raises(TypeError, match="FocusControl"):
        bayesian_optimisation(m, dwell=1e-6, shape=(8, 8), bounds=(-1e-7, 1e-7))
    assert m.calls == [], "reached the instrument"


def test_autofocus_refuses_a_microscope_that_cannot_image():
    m = _FocusOnly()
    with pytest.raises(TypeError, match="STEMImager"):
        bayesian_optimisation(m, dwell=1e-6, shape=(8, 8), bounds=(-1e-7, 1e-7))
    assert m.calls == [], "reached the instrument"


def test_a_single_focus_evaluation_refuses_the_same_microscopes():
    m = _ImagerOnly()
    with pytest.raises(TypeError, match="evaluate_focus_quality requires"):
        evaluate_focus_quality(m, 0.0, 1e-6, (8, 8))
    assert m.calls == [], "reached the instrument"


def test_a_bare_object_is_refused_by_name():
    with pytest.raises(TypeError, match="bayesian_optimisation requires"):
        bayesian_optimisation(
            object(), dwell=1e-6, shape=(8, 8), bounds=(-1e-7, 1e-7)
        )


def test_a_declared_absence_of_defocus_refuses_before_the_beam_is_touched():
    m = _DeclinesDefocus(rng=np.random.default_rng(0))
    with pytest.raises(CapabilityUnavailableError, match="defocus"):
        bayesian_optimisation(m, dwell=1e-6, shape=(8, 8), bounds=(-1e-7, 1e-7))
    with pytest.raises(CapabilityUnavailableError, match="defocus"):
        evaluate_focus_quality(m, 0.0, 1e-6, (8, 8))
    assert m.calls == [], "reached the instrument"


def test_an_instrument_that_declares_nothing_is_not_blocked():
    m = MockMicroscope(rng=np.random.default_rng(0))
    assert not hasattr(m, "declared_capabilities")
    evaluate_focus_quality(m, 0.0, 1e-6, (8, 8))
    assert [name for name, _ in m.calls]
