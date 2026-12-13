"""The three ways the alignment looks at the beam, and the one shape they answer in."""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.mock import MockMicroscope
from nimbus.alignments.nanobeam.observers import (
    ACT_THRESHOLD,
    CameraObserver,
    HaadfObserver,
    Observation,
    OperatorObserver,
)


def _scope(mode):
    scope = MockMicroscope()
    scope.select_function_mode(mode)
    return scope


# --- A: camera ----------------------------------------------------------------


def test_the_camera_sees_a_centred_probe_in_align():
    obs = CameraObserver(_scope("Alignment")).observe("probe")
    assert obs.source == "camera" and obs.quantity == "probe"
    assert abs(obs.values["dx_px"]) < 0.2 and abs(obs.values["dy_px"]) < 0.2
    assert obs.usable
    assert obs.image is not None


def test_the_camera_reports_how_far_the_probe_is_off_target():
    scope = _scope("Alignment")
    scope.set_deflector("BA1", 0x7800, 0x7EE0 + 0x100)
    obs = CameraObserver(scope).observe("probe")
    assert obs.values["dy_px"] > 10


def test_a_probe_pushed_off_the_camera_is_not_usable():
    scope = _scope("Alignment")
    scope.set_deflector("BA1", 0x7800 + 0x1800, 0x7EE0)  # ~380 px away
    obs = CameraObserver(scope).observe("probe")
    assert not obs.usable


def test_a_saturating_exposure_asks_for_less():
    obs = CameraObserver(_scope("Alignment"), exposure_s={"probe": 0.5}).observe("probe")
    assert obs.values["saturated_fraction"] > 0
    assert any("reduce the probe exposure" in r for r in obs.reasons)


def test_the_camera_sees_the_disc_in_mag():
    obs = CameraObserver(_scope("MAG")).observe("disc")
    assert obs.usable
    assert obs.values["diameter_px"] == pytest.approx(80.0, rel=0.05)


@pytest.mark.parametrize("mode, quantity", [("MAG", "probe"), ("Alignment", "disc")])
def test_the_camera_refuses_a_quantity_in_the_wrong_mode(mode, quantity):
    with pytest.raises(RuntimeError):
        CameraObserver(_scope(mode)).observe(quantity)


def test_an_exposure_over_the_camera_limit_is_refused_before_any_frame():
    scope = _scope("Alignment")
    with pytest.raises(ValueError, match="camera limit"):
        CameraObserver(scope, exposure_s={"probe": 2.0}, max_exposure_s=0.5)
    assert not any(c[0] == "acquire_beam_image" for c in scope.calls)


def test_a_microscope_without_a_beam_camera_is_refused():
    class NoCamera:
        pass

    with pytest.raises(TypeError, match="cannot image the beam"):
        CameraObserver(NoCamera())


def test_an_observation_records_as_plain_data_without_the_image():
    obs = CameraObserver(_scope("Alignment")).observe("probe")
    rec = obs.record()
    assert "image" not in rec
    assert rec["source"] == "camera"
    assert rec["function_mode"]["index"] == 0


# --- B: HAADF -------------------------------------------------------------------


def test_haadf_gives_sharpness_in_mag():
    obs = HaadfObserver(_scope("MAG"), dwell_s=1e-6, shape=(64, 64)).observe("sharpness")
    assert obs.source == "haadf"
    assert "gradient_energy" in obs.values


def test_haadf_refuses_align_and_other_quantities():
    with pytest.raises(RuntimeError):
        HaadfObserver(_scope("Alignment"), dwell_s=1e-6, shape=(64, 64)).observe("sharpness")
    with pytest.raises(ValueError):
        HaadfObserver(_scope("MAG"), dwell_s=1e-6, shape=(64, 64)).observe("probe")


# --- C: operator ------------------------------------------------------------------


def _scripted(*answers):
    replies = iter(answers)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return next(replies)

    return ask, asked


def test_the_operator_answers_are_recorded_as_judgements():
    ask, asked = _scripted("y", "n")
    obs = OperatorObserver(ask).observe("probe")
    assert obs.values == {"centred": True, "round": False}
    assert obs.confidence == 1.0 and obs.usable
    assert len(asked) == 2


def test_cannot_tell_is_not_acted_on():
    ask, _ = _scripted("?", "y")
    obs = OperatorObserver(ask).observe("probe")
    assert obs.values["centred"] is None
    assert obs.confidence == 0.0 and not obs.usable


def test_an_unclear_reply_is_asked_again_then_given_up():
    ask, asked = _scripted("maybe", "", "dunno")
    obs = OperatorObserver(ask, max_tries=3).observe("disc")
    assert obs.values["centred"] is None
    assert len(asked) == 3
    assert not obs.usable


def test_the_operator_is_not_asked_about_the_probe_in_mag():
    ask, asked = _scripted("y", "y")
    with pytest.raises(RuntimeError):
        OperatorObserver(ask, microscope=_scope("MAG")).observe("probe")
    assert asked == []


def test_every_observer_answers_with_the_same_type():
    ask, _ = _scripted("y", "y")
    for obs in (
        CameraObserver(_scope("Alignment")).observe("probe"),
        HaadfObserver(_scope("MAG"), dwell_s=1e-6, shape=(32, 32)).observe("sharpness"),
        OperatorObserver(ask).observe("probe"),
    ):
        assert isinstance(obs, Observation)
        assert 0.0 <= obs.confidence <= 1.0
        assert isinstance(obs.record(), dict)


def test_the_act_threshold_matches_the_noise_bound():
    assert ACT_THRESHOLD == 0.5



def test_every_alignment_frame_comes_from_the_screen_camera():
    """The bottom camera is for the final capture, never the alignment."""
    for mode, quantity in (("Alignment", "probe"), ("MAG", "disc")):
        scope = _scope(mode)
        CameraObserver(scope).observe(quantity)
        acquisitions = [c[0] for c in scope.calls if c[0].startswith("acquire_")]
        assert acquisitions == ["acquire_beam_image"]


def test_a_frame_the_server_had_to_retry_says_so_on_the_observation():
    """F200 2026-12-04: the server retries a refused screen-camera frame once."""
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.alignments.nanobeam.observers import CameraObserver

    scope = MockMicroscope()
    scope.select_function_mode("Alignment")
    real = scope.acquire_beam_image

    def retried(exposure_s):
        frame = dict(real(exposure_s))
        frame["camera_refusals"] = [{"frame": 41, "attempt": 1}]
        return frame

    scope.acquire_beam_image = retried
    obs = CameraObserver(scope, exposure_s={"probe": 0.02}).observe("probe")
    assert any("refused 1 time(s) before this frame (server frame 41)" in r for r in obs.reasons)
    assert obs.record()["reasons"] == list(obs.reasons)
