"""Declared pre- and postconditions (H-5 item 2, 2026-11-30)."""

from __future__ import annotations

import json
import warnings

import pytest

from nimbus.microscopes.mock import DetectorMockMicroscope, MockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.microscopes.types import ScreenPosition
from nimbus.runs import run_context
from nimbus.runs.conditions import (
    DECLARATIONS,
    REVERSIBILITY,
    PostconditionError,
    PreconditionError,
    read_state,
)

SAMPLE = "fkf-au-20261130-01"


def _lut(scope, tmp_path, **kw):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    return run_lut_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05,
                          survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3,
                          ed_binning=2, data_root=tmp_path, detector_settle_s=0.0, **kw)


def _scope():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _conditions(tmp_path) -> dict:
    import h5py

    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs, "r") as h:
        return {k: (v.decode() if isinstance(v, bytes) else v)
                for k, v in h["entry/nimbus_conditions"].attrs.items()}


# --- the declarations themselves --------------------------------------------------------


def test_every_experiment_with_a_run_context_is_declared():
    """A new experiment without a declaration would run unchecked."""
    import pathlib
    import re

    root = pathlib.Path(__file__).parents[1] / "src/nimbus/experiments"
    names = set()
    for path in root.rglob("*.py"):
        text = path.read_text()
        for m in re.finditer(r"run_context\(\s*\"(\w+)\"", text):
            names.add(m.group(1))
    assert names and names <= set(DECLARATIONS), names - set(DECLARATIONS)


def test_every_declaration_names_a_known_reversibility_class():
    assert {d.reversibility for d in DECLARATIONS.values()} <= set(REVERSIBILITY)


def test_unreadable_fields_are_unknown_not_wrong():
    class Bare:
        pass

    state = read_state(Bare(), ["screen", "imaging_mode", "beam_blanked"])
    assert {r.status for r in state.values()} == {"unreadable"}


def test_a_read_that_fails_is_recorded_as_an_error_not_a_value():
    from nimbus.microscopes import faults

    scope = MockMicroscope()
    scope.inject("get_beam_blanked", faults.eos_error("get_beam_blanked"))
    reading = read_state(scope, ["beam_blanked"])["beam_blanked"]
    assert reading.status == "error" and "[EOS]" in reading.detail


# --- before -----------------------------------------------------------------------------------


def test_a_stem_scan_in_tem_mode_is_refused_before_anything_is_acquired(tmp_path):
    scope = _scope()
    scope.imaging_mode = "TEM"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(PreconditionError, match="imaging_mode is 'TEM', must be 'STEM'"):
            _lut(scope, tmp_path)
    names = [n for n, _ in scope.calls]
    assert not {"acquire_haadf_mdp", "acquire_ed_at", "retract_detector"} & set(names)
    record = _conditions(tmp_path)
    assert json.loads(record["failed_before"])
    assert json.loads(record["read_before"])["imaging_mode"]["value"] == "TEM"


def test_a_camera_scan_with_the_screen_down_is_refused(tmp_path):
    scope = _scope()
    scope.screen_down()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(PreconditionError, match="screen is 'down', must be 'up'"):
            _lut(scope, tmp_path)
    assert "acquire_ed_at" not in [n for n, _ in scope.calls]


def test_an_unreadable_screen_does_not_refuse_the_run(tmp_path, monkeypatch):
    scope = _scope()
    monkeypatch.setattr(scope, "get_screen_position", lambda: ScreenPosition.UNKNOWN)
    result = _lut(scope, tmp_path)
    assert result.done.all()
    assert json.loads(_conditions(tmp_path)["read_before"])["screen"]["status"] == "unreadable"


# --- after ------------------------------------------------------------------------------------


def test_a_clean_run_records_both_readings_and_passes(tmp_path):
    _lut(_scope(), tmp_path)
    record = _conditions(tmp_path)
    assert record["experiment"] == "lut_4dstem" and record["reversibility"] == "beam"
    assert json.loads(record["failed_before"]) == json.loads(record["failed_after"]) == []
    before, after = json.loads(record["read_before"]), json.loads(record["read_after"])
    assert before["haadf_inserted"]["value"] is True and after == before


def test_a_run_that_leaves_the_haadf_out_raises_naming_it_with_the_data_kept(tmp_path,
                                                                            monkeypatch):
    from nimbus.experiments.pointwise_4dstem.pointwise_4dstem import _HaadfPath

    monkeypatch.setattr(_HaadfPath, "restore", lambda self: None)   # forgets to put it back
    scope = _scope()
    with pytest.raises(PostconditionError, match="haadf_inserted was True before, False after"):
        _lut(scope, tmp_path)
    import h5py

    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs, "r") as h:
        assert bool(h["entry/nimbus/complete"][()]) is True       # the data is whole
    assert json.loads(_conditions(tmp_path)["failed_after"])
    assert scope.get_beam_blanked() is True                        # and the beam is safe


def test_the_failure_path_records_the_before_reading(tmp_path):
    from nimbus.microscopes import faults

    scope = _scope()
    scope.inject("acquire_ed_at", faults.eos_error("acquire_ed_at"), at=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError):
            _lut(scope, tmp_path)
    record = _conditions(tmp_path)
    assert json.loads(record["read_before"])["imaging_mode"]["value"] == "STEM"
    assert record["read_after"] == "null"      # not read on a failure: the link may be gone


def test_a_run_context_without_a_declaration_just_runs():
    scope = MockMicroscope()
    with run_context("not_an_experiment", microscope=scope):
        pass
