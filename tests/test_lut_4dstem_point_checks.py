"""Per-point checks of a LUT 4D-STEM scan (2026-11-30): stalls, stale frames, setup.

On the F200 a ~30 s ``camera.snapshot`` stall recurred in three of four 10x10
runs and returned a frame nothing checked; the archive said "once per hold" for
the MDP setup from the hold's request, not from what each point did.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import run_lut_4dstem
from nimbus.experiments.lut_4dstem.lut_4dstem import (
    CAMERA_STALL_MIN_S, _camera_seconds, camera_stall_threshold_s)
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261118-01"


def _scope():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _run(scope, tmp_path, **kw):
    return run_lut_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05,
                          survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3,
                          ed_binning=2, data_root=tmp_path, detector_settle_s=0.0, **kw)


def _acquisition(tmp_path):
    import zarr

    (store,) = list(tmp_path.rglob("*.zarr"))
    return zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]


def test_the_threshold_is_ten_exposures_never_under_the_floor():
    assert camera_stall_threshold_s(0.05) == CAMERA_STALL_MIN_S
    assert camera_stall_threshold_s(None) == CAMERA_STALL_MIN_S
    assert camera_stall_threshold_s(2.0) == pytest.approx(20.0)


def test_camera_seconds_sum_snapshots_and_discards_else_the_camera_phase():
    beam = {"calls_s": [["mdp.set_lut", 0.3], ["camera.discard", 0.2],
                        ["camera.snapshot", 0.2]], "camera_call_s": 9.0}
    assert _camera_seconds(beam) == pytest.approx(0.4)
    assert _camera_seconds({"calls_s": [["mdp.set_lut", 0.3]], "camera_call_s": 0.7}) == 0.7
    assert np.isnan(_camera_seconds({}))


def test_a_stalled_point_is_flagged_named_and_kept(tmp_path, capsys):
    scope = _scope()
    scope.camera_stall_at = {4: 30.03}
    result = _run(scope, tmp_path)
    assert int(result.done.sum()) == 16                # flagged, not dropped or retaken
    acq = _acquisition(tmp_path)
    stalled = np.asarray(acq["camera_stalled"][...])
    assert stalled.sum() == 1
    (r,), (c,) = np.nonzero(stalled)
    assert np.asarray(acq["seconds_camera"][...])[r, c] == pytest.approx(30.03)
    assert any("camera stalled at 1 point(s)" in n and "30.0 s" in n for n in result.notes)
    assert "camera took 30.0 s" in capsys.readouterr().out


def test_a_stale_frame_is_flagged(tmp_path):
    scope = _scope()
    scope.stale_frame_at = {5}
    result = _run(scope, tmp_path)
    repeats = np.asarray(_acquisition(tmp_path)["frame_repeats_previous"][...])
    assert repeats.sum() == 1
    assert any("byte-identical to the previous point's" in n for n in result.notes)


def test_a_clean_run_flags_nothing(tmp_path):
    result = _run(_scope(), tmp_path)
    acq = _acquisition(tmp_path)
    assert np.asarray(acq["camera_stalled"][...]).sum() == 0
    assert np.asarray(acq["frame_repeats_previous"][...]).sum() == 0
    assert not any("stalled" in n or "byte-identical" in n for n in result.notes)


def test_the_archive_records_the_setup_each_point_ran(tmp_path):
    """Set at the hold's first point, reused after: per point, as the server ran it."""
    _run(_scope(), tmp_path)
    setup = np.asarray(_acquisition(tmp_path)["mdp_point_setup_applied"][...])
    assert sorted(setup.ravel().tolist()) == [0] * 15 + [1]


def test_without_a_hold_the_setup_is_recorded_as_unknown(tmp_path):
    _run(_scope(), tmp_path, hold_mdp=False, snapshot_camera="detectorext")
    setup = np.asarray(_acquisition(tmp_path)["mdp_point_setup_applied"][...])
    assert (setup == -1).all()


# --- the dose-rate figure (camera dose, 2026-11-30) --------------------------------------


def test_each_pattern_records_its_peak_counts_per_pixel_per_second(tmp_path):
    result = _run(_scope(), tmp_path)
    acq = _acquisition(tmp_path)
    peak = np.asarray(acq["peak_counts"][...])
    rate = np.asarray(acq["peak_counts_per_s"][...])
    assert np.isfinite(peak).all() and (peak > 0).all()
    assert rate == pytest.approx(peak / 0.05)
    assert float(acq.attrs["_field_exposure_s"]) == pytest.approx(0.05)
    assert any(n.startswith("peak counts/pixel/s") for n in result.notes)


def test_patterns_near_full_scale_are_named_in_the_notes(tmp_path, monkeypatch):
    from nimbus.experiments.lut_4dstem import lut_4dstem

    original = lut_4dstem._Cube.store

    def bright(self, r, c, frame, *args, **kwargs):
        frame = np.asarray(frame).copy()
        if (r, c) == (1, 1):
            frame.flat[0] = int(0.95 * np.iinfo(frame.dtype).max)
        return original(self, r, c, frame, *args, **kwargs)

    monkeypatch.setattr(lut_4dstem._Cube, "store", bright)
    result = _run(_scope(), tmp_path, max_saturated_fraction=1.0)
    (note,) = [n for n in result.notes if n.startswith("peak counts/pixel/s")]
    assert "1 pattern(s) reached 90% of full scale" in note
