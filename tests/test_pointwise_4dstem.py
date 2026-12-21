"""Point-by-point 4D-STEM on the phantom specimen, and the parts it is built from."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nimbus.experiments.pointwise_4dstem import (
    CameraProtectionStop,
    run_pointwise_4dstem,
    scan_grid_m,
    scan_order,
)
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.processing.drift import measure_drift

SAMPLE = "fkf-au-20261111-01"


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    """Never deposit test runs into a real Kadi configured on this machine."""
    for name in ("NIMBUS_CATALOG_HOST", "NIMBUS_CATALOG_PAT"):
        monkeypatch.delenv(name, raising=False)


def _scope(**phantom):
    """The F200's sequencing: the camera refuses while the HAADF is in."""
    from nimbus.microscopes.mock import DetectorMockMicroscope

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom(**phantom)
    return scope


def _run(scope, tmp_path, **kwargs):
    args = dict(sample_id=SAMPLE, scan_shape=(16, 16), step_m=10e-9, ed_exposure=0.05,
                survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
                data_root=tmp_path, detector_settle_s=0.0)
    args.update(kwargs)
    return run_pointwise_4dstem(scope, **args)


# --- grid and order ------------------------------------------------------------


def test_the_grid_is_centred_and_evenly_spaced():
    xs, ys = scan_grid_m((3, 4), 2e-9, centre_m=(1e-9, 0.0))
    assert xs == pytest.approx([-1e-9, 1e-9, 3e-9])
    assert ys == pytest.approx([-3e-9, -1e-9, 1e-9, 3e-9])


def test_serpentine_order_visits_every_point_once_without_flyback():
    order = scan_order((3, 4))
    assert len(order) == len(set(order)) == 12
    assert order[3] == (0, 3) and order[4] == (1, 3)  # turns, does not jump back


# --- drift ------------------------------------------------------------------------


def test_drift_is_measured_on_the_phantom_and_noise_is_not_trusted():
    rng = np.random.default_rng(0)
    phantom = SpecimenPhantom()
    a = phantom.haadf((200, 200), 1e-9, rng)
    phantom.drift_m = (-4.3e-9, 7.6e-9)
    d = measure_drift(a, phantom.haadf((200, 200), 1e-9, rng))
    assert (d.d_row, d.d_col) == pytest.approx((4.3, -7.6), abs=0.3)
    assert d.confidence > 0.9
    for seed in range(50):
        r = np.random.default_rng(seed)
        # Judged smoothed (2026-12-20), noise spreads wider than raw (max 0.16 at 96 px over
        # 300 seeds), still far below the 0.5 bar every caller uses.
        assert measure_drift(r.standard_normal((96, 96)), r.standard_normal((96, 96))).confidence < 0.3


# --- park_beam ------------------------------------------------------------------------


def test_park_beam_needs_a_survey_and_stays_inside_its_field():
    scope = _scope()
    with pytest.raises(RuntimeError, match="survey first"):
        scope.park_beam((0.0, 0.0))
    scope.acquire_haadf(1e-6, (100, 100))
    scope.park_beam((10e-9, -20e-9))
    assert scope.parked_m == (10e-9, -20e-9)
    with pytest.raises(ValueError, match="outside the survey field"):
        scope.park_beam((80e-9, 0.0))


def test_the_server_parks_without_a_raster_and_checks_both_returns():
    from nimbus.servers.jeol.server import JEOLControl

    calls = []

    class _Det:
        def set_scanmode(self, mode):
            calls.append(("scanmode", mode))
            return {"status": "OK"}

        def set_spotposition(self, X, Y):  # noqa: N803 - vendor spelling
            calls.append(("spot", X, Y))
            return {"status": "OK"}

    control = JEOLControl.__new__(JEOLControl)
    control._haadf = lambda: (_Det(), "HAADF")
    control._pixel_size_m = lambda shape: 1e-9
    with pytest.raises(RuntimeError, match="survey first"):
        control.park_beam((0.0, 0.0))
    control._last_survey_shape = (100, 100)
    reply = control.park_beam((10e-9, -20e-9))
    assert reply == {"row": 60, "col": 30, "survey_shape": [100, 100],
                     "reentered_through_scan": False, "position_only": False}
    assert calls == [("scanmode", 1), ("spot", 30, 60)]
    with pytest.raises(ValueError, match="outside"):
        control.park_beam((80e-9, 0.0))


def _f200_scan_handle(calls, haadf_in=True):
    """The F200's HAADF scan handle as measured 2026-11-16: the imaging area
    only in Scan mode, Spot -> Spot refused, every scan setter refused with
    the HAADF retracted."""

    class _Det:
        mode = 0

        def set_scanmode(self, mode):
            calls.append(("scanmode", mode))
            if not haadf_in or (mode == 1 and self.mode == 1):
                return {"status": "FAILED"}
            self.mode = mode
            return {"status": "OK"}

        def set_spotposition(self, X, Y):  # noqa: N803
            calls.append(("spot", X, Y))
            return {"status": "OK"} if haadf_in and self.mode == 1 else {"status": "FAILED"}

        def set_imaging_area(self, Width, Height):  # noqa: N803
            calls.append(("area", Width, Height))
            return {"status": "OK"} if haadf_in and self.mode == 0 else {"status": "FAILED"}

    return _Det()


def test_a_second_park_moves_the_position_only_without_a_raster():
    from nimbus.servers.jeol.server import JEOLControl

    calls = []
    det = _f200_scan_handle(calls)
    control = JEOLControl.__new__(JEOLControl)
    control._haadf = lambda: (det, "HAADF")
    control._pixel_size_m = lambda shape: 1e-9
    control._last_survey_shape = (100, 100)

    first = control.park_beam((0.0, 0.0))
    second = control.park_beam((10e-9, 0.0))

    assert first["position_only"] is False
    assert second["position_only"] is True and second["reentered_through_scan"] is False
    assert calls[-2:] == [("scanmode", 1), ("spot", 50, 60)]
    assert ("scanmode", 0) not in calls


def test_spot_left_by_someone_else_is_reentered_through_scan():
    """Spot set outside this server (TEM Center): not ``_parked``, so no
    position-only move; Spot is re-entered through Scan."""
    from nimbus.servers.jeol.server import JEOLControl

    calls = []
    det = _f200_scan_handle(calls)
    det.mode = 1
    control = JEOLControl.__new__(JEOLControl)
    control._haadf = lambda: (det, "HAADF")
    control._pixel_size_m = lambda shape: 1e-9
    control._last_survey_shape = (100, 100)

    reply = control.park_beam((10e-9, 0.0))

    assert reply["reentered_through_scan"] is True
    assert calls == [("scanmode", 1), ("scanmode", 0), ("scanmode", 1), ("spot", 50, 60)]


def test_a_parked_beam_moves_by_position_only_after_the_haadf_retracts():
    """The one-survey 4D scan: park with the HAADF in, retract once, then move.
    Modelled on the hypothesis under test: the retracted handle refuses the
    MODE change but accepts a POSITION while the beam is already parked."""
    from nimbus.servers.jeol.server import JEOLControl

    calls = []

    class _Det:
        mode, haadf_in = 0, True

        def set_scanmode(self, mode):
            calls.append(("scanmode", mode))
            if not self.haadf_in or (mode == 1 and self.mode == 1):
                return {"status": "FAILED"}
            self.mode = mode
            return {"status": "OK"}

        def set_spotposition(self, X, Y):  # noqa: N803
            calls.append(("spot", X, Y))
            return {"status": "OK"} if self.mode == 1 else {"status": "FAILED"}

    det = _Det()
    control = JEOLControl.__new__(JEOLControl)
    control._haadf = lambda: (det, "HAADF")
    control._pixel_size_m = lambda shape: 1e-9
    control._last_survey_shape = (100, 100)

    assert control.park_beam((0.0, 0.0))["position_only"] is False
    det.haadf_in = False
    reply = control.park_beam((10e-9, 0.0))
    assert reply["position_only"] is True
    assert calls[-2:] == [("scanmode", 1), ("spot", 50, 60)]


def test_position_only_is_never_tried_unless_this_server_parked_the_beam():
    """A raster may be running; an accepted position would fake a park."""
    from nimbus.servers.jeol.server import JEOLControl

    calls = []
    control = JEOLControl.__new__(JEOLControl)
    control._haadf = lambda: (_f200_scan_handle(calls, haadf_in=False), "HAADF")
    control._pixel_size_m = lambda shape: 1e-9
    control._last_survey_shape = (100, 100)
    control._parked = False

    with pytest.raises(RuntimeError, match="refused"):
        control.park_beam((0.0, 0.0))
    assert not any(c[0] == "spot" for c in calls)


def test_parking_with_the_haadf_retracted_is_refused_not_ignored():
    from nimbus.servers.jeol.server import JEOLControl

    calls = []
    control = JEOLControl.__new__(JEOLControl)
    control._haadf = lambda: (_f200_scan_handle(calls, haadf_in=False), "HAADF")
    control._pixel_size_m = lambda shape: 1e-9
    control._last_survey_shape = (100, 100)

    with pytest.raises(RuntimeError, match="HAADF is retracted"):
        control.park_beam((0.0, 0.0))
    assert not any(c[0] == "spot" for c in calls)


# --- the scan ---------------------------------------------------------------------------


def test_a_scan_fills_the_cube_and_packages_a_valid_shape(tmp_path):
    import h5py

    result = _run(_scope(), tmp_path)
    assert result.cube_shape == (16, 16, 128, 128)
    assert result.done.all()
    (nxs,) = list(tmp_path.rglob("acquisition.nxs"))
    with h5py.File(nxs) as f:
        cube = f["entry/measurement/event_00000/diffraction_4d"]
        assert cube["image_4d/real"].shape == (16, 16, 128, 128)
        assert cube["acquisition/points_done"][()].all()
        assert "virtual_dark_field" in cube["acquisition"]
        assert f["entry/measurement/event_00000/image/image_2d/real"].shape == (200, 200)


def test_the_virtual_dark_field_shows_the_particles(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, scan_shape=(20, 20), step_m=8e-9)
    xs, ys = scan_grid_m((20, 20), 8e-9)
    truth = np.array([[scope.specimen.particle_at(x, y) is not None for y in ys] for x in xs])
    assert truth.any() and not truth.all()
    df = result.virtual_df
    assert df[truth].mean() > df[~truth].mean() + 5 * df[~truth].std() / math.sqrt((~truth).sum())


def test_an_oversized_scan_is_refused_after_one_pattern(tmp_path):
    scope = _scope()
    with pytest.raises(ValueError, match="would store"):
        _run(scope, tmp_path, max_bytes=1e5)
    assert sum(1 for c in scope.calls if c[0] == "acquire_ed") == 1


def test_a_saturating_pattern_stops_the_scan_and_keeps_what_was_taken(tmp_path):
    import h5py

    scope = _scope(flux_per_s=4e9)
    with pytest.raises(CameraProtectionStop, match="saturated"):
        _run(scope, tmp_path)
    # Stopped at the very first pattern: the camera was exposed once, no grid
    # was scanned, and the run still left an archive that says it stopped.
    assert sum(1 for c in scope.calls if c[0] == "acquire_ed") == 1
    (nxs,) = list(tmp_path.rglob("acquisition.nxs"))
    with h5py.File(nxs) as f:
        assert "diffraction_4d" not in f["entry/measurement"].get("event_00000", {})
    import json

    (manifest,) = list(tmp_path.rglob("run.json"))
    assert json.loads(manifest.read_text())["complete"] is False


def test_a_stop_mid_scan_keeps_the_patterns_already_taken(tmp_path):
    scope = _scope()
    original = scope.acquire_ed
    count = {"n": 0}

    def flaky(**kwargs):
        count["n"] += 1
        if count["n"] == 40:
            scope.specimen.flux_per_s = 4e9  # the beam current jumps
        return original(**kwargs)

    scope.acquire_ed = flaky
    with pytest.raises(CameraProtectionStop):
        _run(scope, tmp_path)
    import zarr

    (store,) = list(tmp_path.rglob("*.zarr"))
    done = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition/points_done"][...]
    assert done.sum() == 39


def test_drift_during_the_scan_is_corrected_from_the_re_survey(tmp_path):
    scope = _scope()
    original = scope.acquire_ed
    count = {"n": 0}

    def drifting(**kwargs):
        count["n"] += 1
        if count["n"] == 60:
            scope.specimen.drift_m = (6e-9, -5e-9)  # the specimen moves
        return original(**kwargs)

    scope.acquire_ed = drifting
    result = _run(scope, tmp_path, drift_every=64)
    used = [row for row in result.drift_log if row[4]]
    assert used, result.drift_log
    # 6 nm of drift at 1 nm pixels: about 6 px measured, then corrected.
    _, d_row, d_col, confidence, _ = used[-1]
    assert (d_row, d_col) == pytest.approx((-6.0, 5.0), abs=0.6)
    # After the correction the beam goes where the specimen now is.
    last = result.positions_m[15, 0]
    xs, ys = scan_grid_m((16, 16), 10e-9)
    assert last[0] == pytest.approx(xs[15] - 6e-9, abs=0.6e-9)
    assert last[1] == pytest.approx(ys[0] + 5e-9, abs=0.6e-9)


def test_a_grid_outside_the_survey_is_refused_before_any_pattern(tmp_path):
    scope = _scope()
    with pytest.raises(ValueError, match="survey field"):
        _run(scope, tmp_path, step_m=20e-9)  # 16 x 20 nm > 200 nm field
    assert not any(c[0] == "acquire_ed" for c in scope.calls)


def test_it_needs_a_microscope_that_can_park_and_diffract():
    class HaadfOnly:
        def acquire_haadf(self, dwell, shape, offset=(0, 0), park_beam_at=None):
            raise AssertionError("never reached")

    with pytest.raises(TypeError, match="BeamParker"):
        run_pointwise_4dstem(HaadfOnly(), sample_id=SAMPLE, scan_shape=(2, 2), step_m=1e-9,
                             ed_exposure=0.1, survey_dwell=1e-6)


# --- the datacube writer -----------------------------------------------------------


def _writer(tmp_path):
    from nimbus.metadata.snapshot import acquisition_snapshot
    from nimbus.nxem import ZarrSink
    from nimbus.nxem.datacube import DatacubeWriter

    snap = acquisition_snapshot(MockMicroscope(), sample_id=SAMPLE)
    sink = ZarrSink(tmp_path / "run.zarr")
    sink.open("r1", snap)
    writer = DatacubeWriter.create(sink, 0, snap, scan_axes_m=(np.arange(3) * 1e-9, np.arange(4) * 1e-9),
                                   frame_shape=(16, 16))
    return sink, writer


def test_a_pattern_is_marked_done_only_once_stored_and_a_cube_reopens(tmp_path):
    from nimbus.nxem.datacube import DatacubeWriter

    sink, writer = _writer(tmp_path)
    writer.write(1, 2, np.full((16, 16), 7, dtype=np.uint16))
    again = DatacubeWriter.reopen(sink, 0)
    mask = again.done_mask()
    assert mask.sum() == 1 and mask[1, 2]
    assert again.shape == (3, 4, 16, 16)


def test_a_pattern_of_the_wrong_size_is_refused(tmp_path):
    _, writer = _writer(tmp_path)
    with pytest.raises(ValueError, match="does not fit"):
        writer.write(0, 0, np.zeros((32, 32), dtype=np.uint16))
    assert not writer.done_mask().any()


def test_only_the_zarr_store_can_hold_a_cube():
    from nimbus.nxem.datacube import DatacubeWriter
    from nimbus.runs import MemorySink

    with pytest.raises(TypeError, match="Zarr working store"):
        DatacubeWriter.create(MemorySink(), 0, {}, scan_axes_m=([0.0], [0.0]), frame_shape=(4, 4))


# --- resume ---------------------------------------------------------------------------


def _interrupted(tmp_path, stop_at=40):
    """A 16x16 scan stopped by a saturating pattern at point ``stop_at``."""
    scope = _scope()
    original = scope.acquire_ed
    count = {"n": 0}

    def flaky(**kwargs):
        count["n"] += 1
        if count["n"] == stop_at:
            scope.specimen.flux_per_s = 4e9
        return original(**kwargs)

    scope.acquire_ed = flaky
    with pytest.raises(CameraProtectionStop):
        _run(scope, tmp_path)
    scope.acquire_ed = original
    scope.specimen.flux_per_s = 2e5          # the operator lowered the current
    (store,) = list(tmp_path.rglob("*.zarr"))
    return scope, store


def test_a_resumed_scan_finishes_the_remaining_points_in_the_same_run(tmp_path):
    import json

    scope, store = _interrupted(tmp_path)
    runs_before = list(tmp_path.rglob("run.json"))
    result = _run(scope, tmp_path, resume_from=store)
    assert result.resumed
    assert result.done.all()
    assert result.points_taken == 16 * 16 - 39
    # Same run directory, same run id; now complete.
    assert list(tmp_path.rglob("run.json")) == runs_before
    manifest = json.loads(runs_before[0].read_text())
    assert manifest["complete"] is True


def test_the_resume_registers_to_the_original_survey_and_records_the_seam(tmp_path):
    import zarr

    scope, store = _interrupted(tmp_path)
    scope.specimen.drift_m = (5e-9, -4e-9)    # the specimen moved while it was down
    result = _run(scope, tmp_path, resume_from=store)
    registration = [row for row in result.drift_log if row[0] == 39][0]
    assert bool(registration[4])
    assert (registration[1], registration[2]) == pytest.approx((-5.0, 4.0), abs=0.6)
    # Points after the seam were shifted to follow the specimen.
    xs, ys = scan_grid_m((16, 16), 10e-9)
    r, c = scan_order((16, 16))[100]
    assert result.positions_m[r, c][0] == pytest.approx(xs[r] - 5e-9, abs=0.6e-9)
    root = zarr.open_group(str(store), mode="r")
    seam = dict(root["entry/nimbus_discontinuity"].attrs)
    assert seam["resumed"] is True and seam["resumed_at_point"] == 39
    assert seam["registered_to_original_survey"] is True


def test_a_resume_that_cannot_register_is_refused_before_any_pattern(tmp_path):
    scope, store = _interrupted(tmp_path)
    scope.specimen = SpecimenPhantom(seed=99)  # a different field altogether
    calls_before = sum(1 for c in scope.calls if c[0] == "acquire_ed")
    from nimbus.experiments.pointwise_4dstem.pointwise_4dstem import ResumeError

    with pytest.raises(ResumeError, match="cannot register"):
        _run(scope, tmp_path, resume_from=store)
    assert sum(1 for c in scope.calls if c[0] == "acquire_ed") == calls_before


def test_the_override_resumes_unregistered_and_says_so(tmp_path):
    import zarr

    scope, store = _interrupted(tmp_path)
    scope.specimen = SpecimenPhantom(seed=99)
    result = _run(scope, tmp_path, resume_from=store, allow_unregistered_resume=True)
    assert result.done.all()
    seam = dict(zarr.open_group(str(store), mode="r")["entry/nimbus_discontinuity"].attrs)
    assert seam["registered_to_original_survey"] is False


def test_a_resume_with_a_different_grid_is_refused(tmp_path):
    from nimbus.experiments.pointwise_4dstem.pointwise_4dstem import ResumeError

    scope, store = _interrupted(tmp_path)
    with pytest.raises(ResumeError, match="grid differs"):
        _run(scope, tmp_path, resume_from=store, step_m=9e-9)


def test_a_finished_scan_has_nothing_to_resume(tmp_path):
    from nimbus.experiments.pointwise_4dstem.pointwise_4dstem import ResumeError

    scope = _scope()
    _run(scope, tmp_path)
    (store,) = list(tmp_path.rglob("*.zarr"))
    with pytest.raises(ResumeError, match="already done"):
        _run(scope, tmp_path, resume_from=store)



# --- the HAADF, moved by nimbus -------------------------------------------------------


def _moves(scope):
    return [c[0] for c in scope.calls if c[0] in ("insert_detector", "retract_detector")]


def test_the_haadf_is_in_for_surveys_out_for_patterns_and_back_at_the_end(tmp_path):
    import zarr

    scope = _scope()                       # HAADF starts inserted
    _run(scope, tmp_path, scan_shape=(8, 8), drift_every=20)
    # out for the patterns; in/out for each of the 3 re-surveys (points 20, 40, 60);
    # back in at the end because that is where it started
    assert _moves(scope) == ["retract_detector"] + ["insert_detector", "retract_detector"] * 3 \
        + ["insert_detector"]
    assert scope.haadf_inserted is True
    (store,) = list(tmp_path.rglob("*.zarr"))
    acq = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]
    assert acq["haadf_moves"].shape == (8, 2)
    assert acq.attrs["_field_haadf_initially_inserted"] is True


def test_every_survey_was_taken_with_the_haadf_in_and_every_pattern_with_it_out(tmp_path):
    scope = _scope()
    states = []
    survey, pattern = scope.acquire_haadf, scope.acquire_ed

    def watched_survey(*a, **k):
        states.append(("survey", scope.haadf_inserted))
        return survey(*a, **k)

    def watched_pattern(*a, **k):
        states.append(("pattern", scope.haadf_inserted))
        return pattern(*a, **k)

    scope.acquire_haadf, scope.acquire_ed = watched_survey, watched_pattern
    _run(scope, tmp_path, scan_shape=(6, 6), drift_every=10)
    assert all(inserted for kind, inserted in states if kind == "survey")
    assert not any(inserted for kind, inserted in states if kind == "pattern")


def test_a_haadf_found_retracted_is_left_retracted(tmp_path):
    from nimbus.microscopes.mock import DetectorMockMicroscope

    scope = DetectorMockMicroscope(haadf_inserted=False)
    scope.specimen = SpecimenPhantom()
    _run(scope, tmp_path, scan_shape=(4, 4))
    assert _moves(scope) == ["insert_detector", "retract_detector"]
    assert scope.haadf_inserted is False


def test_the_haadf_is_put_back_after_a_camera_protection_stop(tmp_path):
    scope, _store = _interrupted(tmp_path)
    assert scope.haadf_inserted is True


def test_a_move_that_does_not_take_stops_the_scan_before_any_pattern(tmp_path):
    scope = _scope()
    scope.retract_detector = lambda: True    # reports still inserted
    with pytest.raises(RuntimeError, match="reports in"):
        _run(scope, tmp_path, scan_shape=(4, 4))
    assert not any(c[0] == "acquire_ed" for c in scope.calls)


def test_without_moving_the_haadf_the_camera_refuses_as_on_the_f200(tmp_path):
    scope = _scope()
    with pytest.raises(RuntimeError, match="camera cannot see past it"):
        _run(scope, tmp_path, scan_shape=(4, 4), move_haadf=False)


def test_detector_axes_are_spatial_frequencies_only_with_a_scale(tmp_path):
    """index x scale in 1/nm, origin pixel 0 -- the 2-D pattern convention."""
    from nimbus.metadata.snapshot import acquisition_snapshot
    from nimbus.nxem import ZarrSink
    from nimbus.nxem.datacube import DatacubeWriter

    snap = acquisition_snapshot(MockMicroscope(), sample_id=SAMPLE)
    for name, scale in (("cal", 0.0172), ("raw", None)):
        sink = ZarrSink(tmp_path / f"{name}.zarr")
        sink.open("r1", snap)
        writer = DatacubeWriter.create(sink, 0, snap, scan_axes_m=([0.0], [0.0]),
                                       frame_shape=(8, 8), detector_scale_inv_nm=scale)
        axis = writer.read_axis("axis_j")
        units = writer._event["diffraction_4d/image_4d/axis_j"].attrs.get("units")
        if scale:
            assert axis[1] == pytest.approx(0.0172) and units == "1/nm"
        else:
            assert list(axis[:3]) == [0, 1, 2] and units is None
