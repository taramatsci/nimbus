"""H-5 fault injection: what a LUT 4D-STEM scan leaves behind when a call fails.

For each fault the real client can raise, at each stage of the scan:

- the original exception reaches the caller, not one raised while cleaning up;
- the instrument is left safe: the MDP hold released, the HAADF back where it
  was found, no live camera;
- the archive is packaged and says it is incomplete;
- a resume takes only the points that are missing, and leaves the stored ones
  as they were.

Written 2026-11-30, after the F200's ~30 s camera stall showed a fault mid-scan
was handled by nothing but luck.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import run_lut_4dstem
from nimbus.microscopes import faults
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.server_build import StaleServerError
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261130-01"
SHAPE = (6, 6)
CUBE = "entry/measurement/event_00000/diffraction_4d"


def _scope() -> DetectorMockMicroscope:
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _run(scope, tmp_path, **kwargs):
    args = dict(sample_id=SAMPLE, scan_shape=SHAPE, ed_exposure=0.05, survey_dwell=1e-6,
                survey_shape=(200, 200), ed_image_size=3, ed_binning=2, data_root=tmp_path,
                detector_settle_s=0.0)
    args.update(kwargs)
    return run_lut_4dstem(scope, **args)


def _expected(name: str):
    return {"stale_server": StaleServerError, "disconnect": ConnectionError,
            "operator_interrupt": KeyboardInterrupt}.get(name, RuntimeError)


def _store(tmp_path):
    (store,) = list(tmp_path.rglob("*.zarr"))
    return store


def _archived_complete(tmp_path) -> bool | None:
    """``entry/nimbus/complete`` of the packaged archive; None when there is none."""
    import h5py

    found = list(tmp_path.rglob("acquisition.nxs"))
    if not found:
        return None
    with h5py.File(found[0], "r") as h:
        return bool(h["entry/nimbus/complete"][()])


def _done(store) -> np.ndarray:
    import zarr

    return np.asarray(zarr.open_group(str(store), mode="r")[
        f"{CUBE}/acquisition/points_done"][...]).astype(bool)


def _patterns(store) -> np.ndarray:
    import zarr

    return np.asarray(zarr.open_group(str(store), mode="r")[f"{CUBE}/image_4d/real"][...])


def assert_safe(scope, haadf_was_in: bool = True) -> None:
    assert not scope.mdp_held, "the MDP hold was left open"
    assert scope.haadf_inserted is haadf_was_in, "the HAADF was not put back"
    assert not (getattr(scope, "mdp_hold_options", None) or {}).get("camera_live")


FAULTS = sorted(faults.MICROSCOPE_FAULTS)


# --- a fault during the patterns ----------------------------------------------------


@pytest.mark.parametrize("name", FAULTS)
@pytest.mark.parametrize("at", [1, 17])
def test_a_fault_mid_scan_leaves_it_safe_and_marked_incomplete(tmp_path, name, at):
    scope = _scope()
    scope.inject("acquire_ed_at", faults.MICROSCOPE_FAULTS[name]("acquire_ed_at"), at=at)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            _run(scope, tmp_path)
    assert_safe(scope)
    assert _archived_complete(tmp_path) is False
    assert _done(_store(tmp_path)).sum() == at


@pytest.mark.parametrize("name", FAULTS)
def test_a_resume_after_a_fault_takes_only_the_missing_points(tmp_path, name):
    scope = _scope()
    scope.inject("acquire_ed_at", faults.MICROSCOPE_FAULTS[name]("acquire_ed_at"), at=11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            _run(scope, tmp_path)
    store = _store(tmp_path)
    done_before, kept = _done(store), _patterns(store)
    taken_before = [n for n, _ in scope.calls].count("acquire_ed_at")

    result = _run(scope, tmp_path, resume_from=store)
    taken = [n for n, _ in scope.calls].count("acquire_ed_at") - taken_before
    assert result.done.all() and taken == SHAPE[0] * SHAPE[1] - int(done_before.sum())
    assert np.array_equal(_patterns(store)[done_before], kept[done_before])
    assert _archived_complete(tmp_path) is True
    assert_safe(scope)


# --- a fault at the other stages ------------------------------------------------------


STAGES = [
    # (method, at): the survey, the targeting check, the HAADF moves, the hold.
    ("acquire_haadf_mdp", 0),
    ("acquire_signal_at", 0),
    ("retract_detector", 0),
    ("mdp_hold_begin", 0),
]


@pytest.mark.parametrize("method,at", STAGES)
@pytest.mark.parametrize("name", ["eos_error", "disconnect", "operator_interrupt"])
def test_a_fault_before_the_patterns_leaves_it_safe_with_nothing_taken(tmp_path, method,
                                                                         at, name):
    scope = _scope()
    scope.inject(method, faults.MICROSCOPE_FAULTS[name](method), at=at)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            _run(scope, tmp_path)
    assert_safe(scope)
    assert [n for n, _ in scope.calls].count("acquire_ed_at") == 0
    assert _archived_complete(tmp_path) in (False, None)


@pytest.mark.parametrize("name", ["eos_error", "disconnect"])
def test_a_hold_that_cannot_be_released_is_warned_and_the_scan_still_finishes(tmp_path,
                                                                              name):
    """The server's lease is the backstop; the scan's own result must survive it."""
    scope = _scope()
    scope.inject("mdp_hold_end", faults.MICROSCOPE_FAULTS[name]("mdp_hold_end"))
    with pytest.warns(RuntimeWarning, match="could not release the MDP hold"):
        result = _run(scope, tmp_path)
    assert result.done.all()
    assert_safe(scope)                       # the after-check's MDP call ended it


@pytest.mark.parametrize("name", ["eos_error", "disconnect"])
def test_a_haadf_that_cannot_go_back_is_warned_and_the_original_fault_kept(tmp_path, name):
    scope = _scope()
    scope.inject("acquire_ed_at", faults.eos_error("acquire_ed_at"), at=5)
    scope.inject("insert_detector", faults.MICROSCOPE_FAULTS[name]("insert_detector"))
    with pytest.warns(RuntimeWarning, match="could not put the HAADF back"):
        with pytest.raises(RuntimeError, match="acquire_ed_at failed"):
            _run(scope, tmp_path)
    assert not scope.mdp_held
    assert _archived_complete(tmp_path) is False


def test_a_fault_in_the_after_check_is_noted_not_raised(tmp_path):
    scope = _scope()
    # The second targeting read is the after-check (the first is before the patterns).
    scope.inject("acquire_signal_at", faults.eos_error("acquire_signal_at"), at=1)
    result = _run(scope, tmp_path)
    assert result.done.all() and result.targeting_after is None
    assert _archived_complete(tmp_path) is True
    assert_safe(scope)


# --- the archive disk -----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(faults.DISK_FAULTS))
def test_a_disk_fault_mid_scan_keeps_the_error_and_stops_the_scan(tmp_path, monkeypatch,
                                                                  name):
    from nimbus.nxem.datacube import DatacubeWriter

    original, count = DatacubeWriter.write, {"n": 0}

    def write(self, row, col, frame):
        count["n"] += 1
        if count["n"] == 8:
            raise faults.DISK_FAULTS[name]()
        return original(self, row, col, frame)

    monkeypatch.setattr(DatacubeWriter, "write", write)
    scope = _scope()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(OSError) as raised:
            _run(scope, tmp_path)
    assert raised.value.strerror == faults.DISK_FAULTS[name]().strerror
    assert_safe(scope)
    # No pattern was taken after the one that could not be written.
    assert [n for n, _ in scope.calls].count("acquire_ed_at") == 8


# --- the mock's own hook ----------------------------------------------------------------


def test_an_injected_fault_fires_once_at_its_call():
    scope = _scope()
    scope.inject("get_detector_inserted", faults.disconnect(), at=2)
    scope.get_detector_inserted()
    scope.get_detector_inserted()
    with pytest.raises(ConnectionError):
        scope.get_detector_inserted()
    assert scope.get_detector_inserted() is True


def test_the_faults_read_as_the_real_client_reports_them():
    assert str(faults.eos_error("acquire_ed_at")) == (
        "acquire_ed_at failed on the microscope server: Exception: "
        "[EOS] An error was returned from the equipment.")
    assert "read timeout=120" in str(faults.pyjem_timeout("acquire_ed_at"))
    assert isinstance(faults.stale_server("mdp_hold_begin"), StaleServerError)


# --- edges: the first pattern, a live camera, a disk that stays full -----------------


@pytest.mark.parametrize("name", ["eos_error", "disconnect", "operator_interrupt"])
def test_a_fault_at_the_first_pattern_leaves_it_safe_and_resumable_from_scratch(tmp_path,
                                                                                name):
    scope = _scope()
    scope.inject("acquire_ed_at", faults.MICROSCOPE_FAULTS[name]("acquire_ed_at"), at=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            _run(scope, tmp_path)
    assert_safe(scope)
    assert _archived_complete(tmp_path) is False


@pytest.mark.parametrize("name", ["eos_error", "pyjem_timeout", "disconnect"])
def test_a_fault_with_the_live_camera_stops_it(tmp_path, name):
    scope = _scope()
    scope.inject("acquire_ed_at", faults.MICROSCOPE_FAULTS[name]("acquire_ed_at"), at=9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            _run(scope, tmp_path, cache_reads=True, camera_live=True)
    assert scope.mdp_hold_options.get("camera_live") is False
    assert_safe(scope)
    assert _archived_complete(tmp_path) is False


def test_a_disk_that_stays_full_still_raises_the_first_failure(tmp_path, monkeypatch):
    """Every write from the 8th on fails, cleanup's included: the first is what is raised."""
    from nimbus.nxem.datacube import DatacubeWriter

    original, count = DatacubeWriter.write, {"n": 0}

    def write(self, row, col, frame):
        count["n"] += 1
        if count["n"] >= 8:
            raise OSError(28, f"No space left on device (write {count['n']})")
        return original(self, row, col, frame)

    monkeypatch.setattr(DatacubeWriter, "write", write)
    scope = _scope()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(OSError, match=r"\(write 8\)"):
            _run(scope, tmp_path)
    assert_safe(scope)


def _read_only(root):
    import os
    import stat

    for dirpath, dirnames, filenames in os.walk(root):
        for name in filenames:
            p = os.path.join(dirpath, name)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        os.chmod(dirpath, os.stat(dirpath).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP
                                                       | stat.S_IWOTH))


def _writable(root):
    import os
    import stat

    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)
        for name in filenames:
            p = os.path.join(dirpath, name)
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


def test_a_disk_gone_read_only_mid_scan_raises_its_own_error_and_leaves_it_safe(
        tmp_path, monkeypatch):
    """``/scratch`` went emergency_ro on 2026-11-26. Every write after that fails."""
    from nimbus.nxem.datacube import DatacubeWriter

    original, count = DatacubeWriter.write, {"n": 0}

    def write(self, row, col, frame):
        count["n"] += 1
        if count["n"] == 8:
            _read_only(tmp_path)
        return original(self, row, col, frame)

    monkeypatch.setattr(DatacubeWriter, "write", write)
    scope = _scope()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(OSError) as raised:
                _run(scope, tmp_path)
    finally:
        _writable(tmp_path)
    assert_safe(scope)
    assert [n for n, _ in scope.calls].count("acquire_ed_at") == 8
    # The pattern's own write is what is raised (image_4d), not the description's.
    assert "image_4d" in str(raised.value), raised.value
    assert any("describing the cube then failed too" in str(w.message) for w in caught)


def test_a_failing_description_does_not_hide_the_fault_that_stopped_the_scan(
        tmp_path, monkeypatch):
    from nimbus.experiments.lut_4dstem import lut_4dstem

    def broken(self, *args, **kwargs):
        raise ValueError("the description could not be written")

    monkeypatch.setattr(lut_4dstem._Cube, "save", broken)
    scope = _scope()
    scope.inject("acquire_ed_at", faults.eos_error("acquire_ed_at"), at=5)
    with pytest.warns(RuntimeWarning, match="describing the cube then failed too"):
        with pytest.raises(RuntimeError, match=r"\[EOS\]"):
            _run(scope, tmp_path)
    assert_safe(scope)


def test_a_description_that_fails_on_a_finished_scan_still_raises(tmp_path, monkeypatch):
    from nimbus.experiments.lut_4dstem import lut_4dstem

    def broken(self, *args, **kwargs):
        raise ValueError("the description could not be written")

    monkeypatch.setattr(lut_4dstem._Cube, "save", broken)
    with pytest.raises(ValueError, match="description could not be written"):
        _run(_scope(), tmp_path)
