"""H-5 fault injection: point-by-point 4D-STEM and the tilt series (2026-11-30).

For each fault the real client raises: the original exception is raised, the
instrument is left safe (HAADF back, live scan stopped, beam blanked), the run
is archived incomplete with what it took, and a resume takes only what is
missing.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nimbus.microscopes import faults
from nimbus.microscopes.mock import DetectorMockMicroscope, MockMicroscope
from nimbus.microscopes.server_build import StaleServerError
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261130-01"
FAULTS = sorted(faults.MICROSCOPE_FAULTS)
CUBE = "entry/measurement/event_00000/diffraction_4d"


def _expected(name: str):
    return {"stale_server": StaleServerError, "disconnect": ConnectionError,
            "operator_interrupt": KeyboardInterrupt}.get(name, RuntimeError)


def _raises(name, fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            fn()


def _count(scope, name):
    return [n for n, _ in scope.calls].count(name)


def _complete(tmp_path) -> bool:
    import h5py

    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs, "r") as h:
        return bool(h["entry/nimbus/complete"][()])


# --- point-by-point 4D-STEM -------------------------------------------------------------


def _pointwise(scope, tmp_path, **kw):
    from nimbus.experiments.pointwise_4dstem import run_pointwise_4dstem

    args = dict(sample_id=SAMPLE, scan_shape=(6, 6), step_m=10e-9, ed_exposure=0.05,
                survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
                data_root=tmp_path, detector_settle_s=0.0)
    args.update(kw)
    return run_pointwise_4dstem(scope, **args)


def _scope4d():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


@pytest.mark.parametrize("name", FAULTS)
@pytest.mark.parametrize("method", ["acquire_ed", "park_beam"])
def test_a_pointwise_fault_leaves_it_safe_and_archived_incomplete(tmp_path, name, method):
    scope = _scope4d()
    scope.inject(method, faults.MICROSCOPE_FAULTS[name](method), at=9)
    _raises(name, lambda: _pointwise(scope, tmp_path))
    assert scope.haadf_inserted is True
    assert scope.get_beam_blanked() is True
    assert _complete(tmp_path) is False


@pytest.mark.parametrize("name", ["eos_error", "disconnect", "operator_interrupt"])
def test_a_pointwise_resume_after_a_fault_takes_only_the_missing_points(tmp_path, name):
    import zarr

    scope = _scope4d()
    scope.inject("acquire_ed", faults.MICROSCOPE_FAULTS[name]("acquire_ed"), at=9)
    _raises(name, lambda: _pointwise(scope, tmp_path))
    (store,) = list(tmp_path.rglob("*.zarr"))
    group = zarr.open_group(str(store), mode="r")
    done = np.asarray(group[f"{CUBE}/acquisition/points_done"][...]).astype(bool)
    kept = np.asarray(group[f"{CUBE}/image_4d/real"][...])[done]
    before = _count(scope, "acquire_ed")

    scope.set_beam_blanked(False)            # the operator unblanks to carry on
    result = _pointwise(scope, tmp_path, resume_from=store)
    assert result.done.all()
    assert _count(scope, "acquire_ed") - before == 36 - int(done.sum())
    group = zarr.open_group(str(store), mode="r")
    assert np.array_equal(np.asarray(group[f"{CUBE}/image_4d/real"][...])[done], kept)
    assert _complete(tmp_path) is True


def test_a_failing_pointwise_description_does_not_hide_the_fault(tmp_path, monkeypatch):
    from nimbus.experiments.pointwise_4dstem import pointwise_4dstem

    def broken(self, *args, **kwargs):
        raise ValueError("the description could not be written")

    monkeypatch.setattr(pointwise_4dstem._Scan, "save", broken)
    scope = _scope4d()
    scope.inject("acquire_ed", faults.eos_error("acquire_ed"), at=5)
    with pytest.warns(RuntimeWarning, match="describing the cube then failed too"):
        with pytest.raises(RuntimeError, match=r"\[EOS\]"):
            _pointwise(scope, tmp_path)


# --- the tilt series ----------------------------------------------------------------------


STEPS = np.deg2rad([0.0, 2.0, 4.0, 6.0, 8.0]).tolist()


def _tilt(scope, tmp_path, **kw):
    from nimbus.experiments.tomography import run_tilt_series

    args = dict(sample_id=SAMPLE, tilt_steps_radians=STEPS, shape=(16, 16),
                use_live_scan=True, settle_seconds=0, align=False, data_root=tmp_path)
    args.update(kw)
    return run_tilt_series(scope, **args)


def _events(store):
    import zarr

    root = zarr.open_group(str(store), mode="r")
    return sorted(k for k in root["entry/measurement"].group_keys() if k.startswith("event_"))


# A disconnect on the HAADF is retried (with_retries), so it is not a fault there.
TILT_CASES = [("move_stage_by", n) for n in FAULTS] + [
    ("acquire_haadf", n) for n in FAULTS if n != "disconnect"]


@pytest.mark.parametrize("method,name", TILT_CASES)
def test_a_tilt_fault_stops_the_live_scan_and_keeps_the_steps_taken(tmp_path, method, name):
    scope = MockMicroscope(rng=np.random.default_rng(0))
    scope.inject(method, faults.MICROSCOPE_FAULTS[name](method), at=2)
    _raises(name, lambda: _tilt(scope, tmp_path))
    names = [n for n, _ in scope.calls]
    assert names.count("start_live_scan") <= names.count("stop_live_scan")
    assert scope.get_beam_blanked() is True
    assert _complete(tmp_path) is False
    (store,) = list(tmp_path.rglob("*.zarr"))
    # The first step is 0 degrees and makes no move, so the 3rd move is step 4.
    assert len(_events(store)) == (3 if method == "move_stage_by" else 2)


def test_a_tilt_resume_after_a_fault_takes_only_the_missing_steps(tmp_path):
    scope = MockMicroscope(rng=np.random.default_rng(0))
    scope.inject("move_stage_by", faults.eos_error("move_stage_by"), at=2)
    _raises("eos_error", lambda: _tilt(scope, tmp_path))
    (store,) = list(tmp_path.rglob("*.zarr"))
    before = _count(scope, "acquire_haadf")

    scope.set_beam_blanked(False)
    _tilt(scope, tmp_path, resume_from=str(store))
    assert len(_events(store)) == len(STEPS)
    assert _count(scope, "acquire_haadf") - before == len(STEPS) - 3


# --- the condenser optics (nanobeam alignment) ------------------------------------------


def _optics_scope():
    scope = MockMicroscope()
    scope.select_function_mode("MAG")
    return scope


@pytest.mark.parametrize("name", FAULTS)
@pytest.mark.parametrize("method", ["set_lens_flc", "set_deflector", "select_function_mode"])
def test_a_fault_mid_alignment_puts_the_column_back(name, method):
    """A lens or deflector write, or a mode change, fails partway: every write so
    far is undone, verified by read-back, and the workflow's own error is raised."""
    from nimbus.alignments.optics_session import OpticsSession

    scope = _optics_scope()
    start = scope.get_optics_state()

    def work(optics):
        optics.nudge_lens("CM", 0x10, why="ramp")
        optics.nudge_deflector("BA1", dx=0x10, why="centre")
        optics.select_function_mode("ALIGN")
        optics.nudge_deflector("CL_STIG", dx=0x10, why="stig")
        optics.nudge_lens("CM", 0x10, why="ramp")

    # The fault lands on the second write, or on the one mode change.
    at = 0 if method == "select_function_mode" else 1
    scope.inject(method, faults.MICROSCOPE_FAULTS[name](method), at=at)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            with OpticsSession(scope) as optics:
                work(optics)
    assert optics.restore_report.complete, optics.restore_report
    scope.select_function_mode("MAG")
    end = scope.get_optics_state()
    assert end["lenses"] == start["lenses"] and end["deflectors"] == start["deflectors"]


def test_a_restore_that_cannot_finish_warns_and_keeps_the_workflows_error():
    from nimbus.alignments.optics_session import OpticsSession

    scope = _optics_scope()
    with pytest.warns(RuntimeWarning, match="NOT fully restored"):
        with pytest.raises(RuntimeError, match=r"\[EOS\]"):
            with OpticsSession(scope) as optics:
                optics.nudge_deflector("BA1", dx=0x10, why="centre")
                # The work fails, then the restore's own write is refused too.
                scope.inject("set_deflector", faults.eos_error("set_deflector"), at=0)
                raise faults.eos_error("acquire_beam_image")
    assert not optics.restore_report.complete


def test_a_restore_stops_at_a_lost_link_instead_of_waiting_on_every_write():
    """Against a dead server each write would wait out the reply deadline."""
    from nimbus.alignments.optics_session import OpticsSession

    scope = _optics_scope()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="boom"):
            with OpticsSession(scope) as optics:
                optics.nudge_lens("CM", 0x10, why="ramp")
                optics.nudge_deflector("BA1", dx=0x10, why="centre")
                optics.nudge_deflector("BA2", dx=0x10, why="centre")
                for method in ("release_lens_flc", "set_deflector", "get_optics_state",
                               "select_function_mode"):
                    for k in range(5):
                        scope.inject(method, faults.disconnect(), at=k)
                raise RuntimeError("boom")
    report = optics.restore_report
    assert not report.complete
    assert any("restore abandoned" in e for e in report.errors)
    assert len(report.errors) == 2          # the lost link, and the abandonment
