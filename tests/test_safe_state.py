"""The beam is blanked when a run fails, and only then (H-5, 2026-11-30)."""

from __future__ import annotations

import warnings

import pytest

from nimbus.microscopes import faults
from nimbus.microscopes.mock import DetectorMockMicroscope, MockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.runs import run_context
from nimbus.runs.safe_state import BLANK_REPLY_S, bounded_replies

SAMPLE = "fkf-au-20261130-01"


def _blanks(scope):
    return [kw["blanked"] for name, kw in scope.calls if name == "set_beam_blanked"]


def test_a_failed_run_blanks_the_beam():
    scope = MockMicroscope()
    with pytest.raises(RuntimeError):
        with run_context("t", microscope=scope):
            raise RuntimeError("boom")
    assert scope.get_beam_blanked() is True and _blanks(scope) == [True]


def test_a_finished_run_leaves_the_beam_alone():
    scope = MockMicroscope()
    with run_context("t", microscope=scope):
        pass
    assert _blanks(scope) == []


def test_ctrl_c_blanks_too():
    scope = MockMicroscope()
    with pytest.raises(KeyboardInterrupt):
        with run_context("t", microscope=scope):
            raise KeyboardInterrupt
    assert scope.get_beam_blanked() is True


def test_a_blank_that_fails_warns_and_the_run_keeps_its_own_error():
    scope = MockMicroscope()
    scope.inject("set_beam_blanked", faults.disconnect())
    with pytest.warns(RuntimeWarning, match="'blank the beam' failed too"):
        with pytest.raises(RuntimeError, match="boom"):
            with run_context("t", microscope=scope):
                raise RuntimeError("boom")


def test_a_microscope_without_a_blanker_is_left_alone():
    class NoBlanker:
        pass

    with pytest.raises(RuntimeError):
        with run_context("t", microscope=NoBlanker()):
            raise RuntimeError("boom")


def test_the_blank_is_bounded_on_a_client_with_a_reply_deadline(monkeypatch):
    from nimbus.microscopes.jeol.f200 import F200Microscope

    monkeypatch.delenv("NIMBUS_REPLY_TIMEOUT_S", raising=False)
    c = F200Microscope.__new__(F200Microscope)
    assert c.reply_deadline_s("set_beam_blanked", {}) == 600.0
    with bounded_replies(c, BLANK_REPLY_S):
        assert c.reply_deadline_s("set_beam_blanked", {}) == BLANK_REPLY_S
    assert c.reply_deadline_s("set_beam_blanked", {}) == 600.0


# --- through the experiments ----------------------------------------------------------


def test_a_lut_scan_that_fails_blanks_and_one_that_finishes_does_not(tmp_path):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    def run(scope, root):
        return run_lut_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05,
                              survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3,
                              ed_binning=2, data_root=root, detector_settle_s=0.0)

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    run(scope, tmp_path / "ok")
    assert _blanks(scope) == []

    scope.inject("acquire_ed_at", faults.eos_error("acquire_ed_at"), at=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match=r"\[EOS\]"):
            run(scope, tmp_path / "fault")
    assert _blanks(scope) == [True]


def test_a_lut_scan_stopped_by_the_operator_is_not_blanked(tmp_path):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    asked = iter([False, False, True])
    result = run_lut_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05,
                            survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3,
                            ed_binning=2, data_root=tmp_path, detector_settle_s=0.0,
                            stop_requested=lambda: next(asked, True))
    assert result.stopped and _blanks(scope) == []


def test_a_particle_loop_that_fails_blanks_the_beam_off_the_particle(tmp_path):
    from nimbus.experiments.multi_modal_particle.particle_loop import (
        run_particle_loop, survey_for_particles)

    scope = MockMicroscope()
    scope.specimen = SpecimenPhantom()
    survey = survey_for_particles(scope, survey_dwell=1e-6, shape=(128, 128))
    scope.inject("acquire_eds", faults.pyjem_timeout("acquire_eds"), at=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="read timeout"):
            run_particle_loop(scope, sample_id=SAMPLE, survey=survey, eds_dwell=1.0,
                              settle_seconds=0.0, data_root=tmp_path)
    assert scope.get_beam_blanked() is True
