"""A LUT 4D-STEM run registered to the survey its region was picked on (2026-12-13)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import (
    RegistrationError,
    register_to_reference,
    run_lut_4dstem,
)
from nimbus.experiments.pointwise_4dstem import CameraProtectionStop
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261213-01"
SHAPE = (200, 200)
REGION = (60, 60, 80, 80)


def _scope() -> DetectorMockMicroscope:
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _reference(scope):
    return scope.acquire_haadf_mdp(dwell=1e-6, shape=SHAPE)


def _run(scope, tmp_path, **kwargs):
    args = dict(sample_id=SAMPLE, scan_shape=(8, 8), ed_exposure=0.05, survey_dwell=1e-6,
                survey_shape=SHAPE, region_px=REGION, ed_image_size=3, ed_binning=2,
                data_root=tmp_path, detector_settle_s=0.0)
    args.update(kwargs)
    return run_lut_4dstem(scope, **args)


def _acquisition(tmp_path):
    import zarr

    (store,) = list(tmp_path.rglob("*.zarr"))
    root = zarr.open_group(str(store), mode="r")
    return store, root["entry/measurement/event_00000/diffraction_4d/acquisition"]


def _ed_calls(scope):
    return [name for name, _ in scope.calls].count("acquire_ed_at")


def test_the_grid_follows_the_specimen_between_reference_and_run(tmp_path):
    scope = _scope()
    reference = _reference(scope)
    scope.specimen.drift_m = (5e-9, -4e-9)       # moved after the region was picked
    result = _run(scope, tmp_path, reference_survey=reference)

    shift = result.registration["shift_px"]
    assert shift == pytest.approx([-5.0, 4.0], abs=0.6)
    assert result.registration["confidence"] >= 0.5
    assert any("registered to the reference survey" in n for n in result.notes)
    # The beam went where the specimen now is: the hold still correlates.
    assert result.hold_correlation > 0.6

    _, acq = _acquisition(tmp_path)
    rows = np.asarray(acq["grid_rows_px"][...])
    assert rows[0] == pytest.approx(60 + 5 - 0.5 + shift[0])   # cell centre + shift
    assert np.asarray(acq["registration_shift_px"][...]) == pytest.approx(shift)
    assert np.asarray(acq["registration_reference_survey"][...]).shape == SHAPE
    stored = json.loads(acq.attrs["_field_registration"])
    assert stored["shift_px"] == pytest.approx(shift)


def test_an_unmoved_field_registers_to_no_shift(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, reference_survey=_reference(scope))
    assert result.registration["shift_px"] == pytest.approx([0.0, 0.0], abs=0.3)


def test_without_a_reference_nothing_is_registered(tmp_path):
    result = _run(_scope(), tmp_path)
    assert result.registration is None


def test_a_different_field_is_refused_before_any_pattern(tmp_path):
    scope = _scope()
    reference = _reference(scope)
    scope.specimen = SpecimenPhantom(seed=99)
    with pytest.raises(RegistrationError, match="cannot register"):
        _run(scope, tmp_path, reference_survey=reference, drift_min_confidence=0.9)
    assert _ed_calls(scope) == 0


def test_a_region_pushed_off_the_field_is_refused(tmp_path):
    scope = _scope()
    reference = _reference(scope)
    scope.specimen.drift_m = (0.0, 8e-9)
    with pytest.raises(RegistrationError, match="outside the survey"):
        _run(scope, tmp_path, reference_survey=reference, region_px=(0, 0, 40, 40))
    assert _ed_calls(scope) == 0


def test_a_reference_of_another_shape_is_refused():
    scope = _scope()
    reference = scope.acquire_haadf_mdp(dwell=1e-6, shape=(100, 100))
    survey = _reference(scope)
    with pytest.raises(RegistrationError, match="same survey_shape"):
        register_to_reference(reference, survey, 0.5)


def test_a_bare_image_is_accepted_as_the_reference():
    scope = _scope()
    survey = _reference(scope)
    reg = register_to_reference(np.asarray(survey.image), survey, 0.5)
    assert reg["shift_px"] == pytest.approx([0.0, 0.0], abs=0.3)


def test_reference_and_resume_together_are_refused(tmp_path):
    scope = _scope()
    with pytest.raises(ValueError, match="not both"):
        _run(scope, tmp_path, reference_survey=_reference(scope), resume_from=tmp_path)


def test_a_registered_scan_resumes_on_its_shifted_grid(tmp_path):
    scope = _scope()
    reference = _reference(scope)
    scope.specimen.drift_m = (5e-9, -4e-9)
    original = scope.acquire_ed_at
    count = {"n": 0}

    def flaky(position, exposure, **kwargs):
        count["n"] += 1
        if count["n"] == 20:
            scope.specimen.flux_per_s = 4e9
        return original(position, exposure, **kwargs)

    scope.acquire_ed_at = flaky
    with pytest.raises(CameraProtectionStop):
        _run(scope, tmp_path, reference_survey=reference)
    scope.acquire_ed_at = original
    scope.specimen.flux_per_s = 2e5
    store, _ = _acquisition(tmp_path)

    result = _run(scope, tmp_path, resume_from=store)
    assert result.resumed and result.done.all()
    assert result.hold_correlation > 0.6


def test_what_the_caller_decided_is_archived_with_the_run(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, reference_survey=_reference(scope),
         extra_parameters={"particle": {"index": 3, "box": (60, 60, 80, 80)}})
    _, acq = _acquisition(tmp_path)
    params = json.loads(acq.attrs["_field_run_parameters"])
    assert params["caller"]["particle"] == {"index": 3, "box": [60, 60, 80, 80]}
