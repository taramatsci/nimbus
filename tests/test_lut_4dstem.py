"""4D-STEM with the beam placed by the MDP lookup table, on the phantom specimen."""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import (
    TargetingError,
    grid_px,
    lut_position,
    run_lut_4dstem,
)
from nimbus.experiments.pointwise_4dstem import CameraProtectionStop
from nimbus.experiments.pointwise_4dstem.pointwise_4dstem import ResumeError
from nimbus.microscopes.mock import DetectorMockMicroscope, MockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261118-01"


def _scope(**phantom) -> DetectorMockMicroscope:
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom(**phantom)
    return scope


def _run(scope, tmp_path, **kwargs):
    args = dict(sample_id=SAMPLE, scan_shape=(12, 12), ed_exposure=0.05, survey_dwell=1e-6,
                survey_shape=(200, 200), ed_image_size=3, ed_binning=2, data_root=tmp_path,
                detector_settle_s=0.0)
    args.update(kwargs)
    return run_lut_4dstem(scope, **args)


def _names(scope):
    return [name for name, _ in scope.calls]


# --- grid and coordinates --------------------------------------------------------


def test_the_grid_is_cell_centres_of_the_region():
    rows, cols = grid_px((2, 4), (10, 20, 40, 80), (200, 200))
    assert rows == pytest.approx([19.5, 39.5])
    assert cols == pytest.approx([29.5, 49.5, 69.5, 89.5])


def test_a_region_outside_the_survey_is_refused():
    with pytest.raises(ValueError, match="not inside"):
        grid_px((4, 4), (150, 0, 100, 100), (200, 200))


def test_a_survey_pixel_maps_to_the_lut_the_server_uses():
    # The centre of a 200-pixel field is the LUT origin; the first pixel is -1.
    assert lut_position(100, 100, (200, 200), 0) == pytest.approx((0.0, 0.0))
    assert lut_position(0, 0, (200, 200), 0) == pytest.approx((-1.0, -1.0))


# --- the run -----------------------------------------------------------------------


def test_one_survey_then_every_pattern_with_the_haadf_moved_once(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path)
    names = _names(scope)
    assert result.done.all() and result.cube_shape[:2] == (12, 12)
    assert names.count("acquire_haadf_mdp") == 1
    assert names.count("acquire_ed_at") == 144
    assert names.count("retract_detector") == 1
    # No TEM-side scan or park on this route.
    assert "park_beam" not in names and "acquire_haadf" not in names
    # Out before the first pattern, back in (as found) at the end.
    assert names.index("retract_detector") < names.index("acquire_ed_at")
    assert scope.haadf_inserted


def test_the_targeting_check_runs_before_any_pattern_and_passes(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path)
    names = _names(scope)
    assert names.index("acquire_signal_at") < names.index("retract_detector")
    before = result.targeting_before
    assert before["passed"] and before["ratio"] >= 2.0
    assert before["signal_bright"] > before["signal_dark"]


def test_the_targeting_is_checked_again_when_the_haadf_ends_in(tmp_path):
    result = _run(_scope(), tmp_path)
    assert result.targeting_after is not None and result.targeting_after["passed"]


def test_no_after_check_when_the_haadf_started_out(tmp_path):
    scope = _scope()
    scope.haadf_inserted = False
    result = _run(scope, tmp_path)
    assert result.targeting_after is None
    assert not scope.haadf_inserted          # put back where it was found


def test_a_held_beam_correlates_with_the_survey(tmp_path, recwarn):
    result = _run(_scope(), tmp_path)
    assert result.hold_correlation > 0.8
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)
                and "follows the survey" in str(w.message)]


def test_a_beam_that_does_not_hold_is_flagged(tmp_path):
    scope = _scope()
    scope.lut_hold_offset_m = (40e-9, 40e-9)
    with pytest.warns(RuntimeWarning, match="neither virtual image follows the survey"):
        result = _run(scope, tmp_path)
    assert result.hold_correlation < 0.5
    assert any("follows the survey" in n for n in result.notes)


def test_a_wrong_mapping_is_refused_before_any_pattern(tmp_path):
    scope = _scope()
    scope.lut_targeting_offset_m = (500e-9, 500e-9)   # lands off the specimen
    with pytest.raises(TargetingError, match="Nothing was acquired"):
        _run(scope, tmp_path)
    assert "acquire_ed_at" not in _names(scope)
    assert scope.haadf_inserted


def test_the_override_continues_after_a_failed_targeting_check_and_says_so(tmp_path):
    scope = _scope()
    scope.lut_targeting_offset_m = (500e-9, 500e-9)
    with pytest.warns(RuntimeWarning):
        result = _run(scope, tmp_path, allow_failed_targeting=True)
    assert not result.targeting_before["passed"]
    assert any("allow_failed_targeting" in n for n in result.notes)


def test_drift_correction_is_refused_until_it_is_built(tmp_path):
    with pytest.raises(NotImplementedError, match="drift"):
        _run(_scope(), tmp_path, drift_every=10)


def test_a_microscope_without_the_lut_is_refused(tmp_path):
    with pytest.raises(TypeError, match="lookup table"):
        _run(MockMicroscope(), tmp_path)


def test_every_pattern_records_where_the_beam_was(tmp_path):
    result = _run(_scope(), tmp_path)
    assert np.isfinite(result.positions_lut).all()
    assert np.abs(result.positions_lut).max() <= 1.0
    assert not result.lut_moved.any()
    assert np.isfinite(result.seconds_per_point).all()


# --- resume ------------------------------------------------------------------------


def _interrupted(tmp_path, stop_at=40):
    """A 12x12 scan stopped by a saturating pattern at pattern ``stop_at``."""
    scope = _scope()
    original = scope.acquire_ed_at
    count = {"n": 0}

    def flaky(position, exposure, **kwargs):
        count["n"] += 1
        if count["n"] == stop_at:
            scope.specimen.flux_per_s = 4e9
        return original(position, exposure, **kwargs)

    scope.acquire_ed_at = flaky
    with pytest.raises(CameraProtectionStop):
        _run(scope, tmp_path)
    scope.acquire_ed_at = original
    scope.specimen.flux_per_s = 2e5          # the operator lowered the current
    (store,) = list(tmp_path.rglob("*.zarr"))
    return scope, store


def test_a_stopped_scan_keeps_its_patterns_and_puts_the_haadf_back(tmp_path):
    import zarr

    scope, store = _interrupted(tmp_path)
    assert scope.haadf_inserted
    done = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition/points_done"][...]
    assert done.sum() == 39


def test_a_resumed_scan_finishes_in_the_same_run(tmp_path):
    scope, store = _interrupted(tmp_path)
    runs_before = list(tmp_path.rglob("run.json"))
    result = _run(scope, tmp_path, resume_from=store)
    assert result.resumed and result.done.all()
    assert result.points_taken == 144 - 39
    assert list(tmp_path.rglob("run.json")) == runs_before


def test_the_resume_registers_to_the_original_survey_and_records_the_seam(tmp_path):
    import zarr

    scope, store = _interrupted(tmp_path)
    scope.specimen.drift_m = (5e-9, -4e-9)    # the specimen moved while it was down
    result = _run(scope, tmp_path, resume_from=store)
    seam = dict(zarr.open_group(str(store), mode="r")["entry/nimbus_discontinuity"].attrs)
    assert seam["resumed"] is True and seam["registered_to_original_survey"] is True
    assert seam["registration_shift_px"] == pytest.approx([-5.0, 4.0], abs=0.6)
    # The points after the seam followed the specimen: the hold still correlates.
    assert result.hold_correlation > 0.6


def test_a_resume_that_cannot_register_is_refused_before_any_pattern(tmp_path):
    scope, store = _interrupted(tmp_path)
    scope.specimen = SpecimenPhantom(seed=99)   # a different field
    taken = _names(scope).count("acquire_ed_at")
    with pytest.raises(ResumeError, match="cannot register"):
        _run(scope, tmp_path, resume_from=store, drift_min_confidence=0.9)
    assert _names(scope).count("acquire_ed_at") == taken


def test_a_resume_with_a_different_grid_is_refused(tmp_path):
    scope, store = _interrupted(tmp_path)
    with pytest.raises(ResumeError, match="grid differs"):
        _run(scope, tmp_path, resume_from=store, scan_shape=(10, 10))


# --- on JEOL, point-by-point 4D-STEM is the LUT route ------------------------------


class _JEOLMock(DetectorMockMicroscope):
    VENDOR = "jeol"


def _jeol_scope():
    scope = _JEOLMock()
    scope.specimen = SpecimenPhantom()
    return scope


def _pointwise(scope, tmp_path, **kwargs):
    from nimbus.experiments.pointwise_4dstem import run_pointwise_4dstem

    args = dict(sample_id=SAMPLE, scan_shape=(8, 8), step_m=10e-9, ed_exposure=0.05,
                survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
                data_root=tmp_path, detector_settle_s=0.0)
    args.update(kwargs)
    return run_pointwise_4dstem(scope, **args)


def test_on_jeol_the_pointwise_scan_runs_on_the_lut_and_never_parks(tmp_path):
    scope = _jeol_scope()
    result = _pointwise(scope, tmp_path)
    names = _names(scope)
    assert "park_beam" not in names and "acquire_haadf" not in names
    assert names.count("acquire_haadf_mdp") == 1 and names.count("acquire_ed_at") == 64
    assert result.done.all() and result.targeting_before["passed"]
    assert result.drift_log == []


def test_the_routed_scan_visits_the_same_metre_grid(tmp_path):
    from nimbus.experiments.pointwise_4dstem import scan_grid_m

    result = _pointwise(_jeol_scope(), tmp_path, centre_m=(5e-9, -10e-9))
    xs, ys = scan_grid_m((8, 8), 10e-9, (5e-9, -10e-9))
    assert result.positions_m[..., 0] == pytest.approx(np.repeat(xs[:, None], 8, axis=1))
    assert result.positions_m[..., 1] == pytest.approx(np.repeat(ys[None, :], 8, axis=0))


def test_the_archive_says_it_was_routed(tmp_path):
    import json

    import zarr

    _pointwise(_jeol_scope(), tmp_path)
    (store,) = list(tmp_path.rglob("*.zarr"))
    acq = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]

    def field(name):
        return acq[name][...] if name in acq else acq.attrs.get(f"_field_{name}")

    assert str(field("beam_positioning")) == "MDP lookup table"
    assert str(field("routed_from")) == "run_pointwise_4dstem"
    parameters = json.loads(str(field("run_parameters")))
    assert parameters["step_m"] == pytest.approx(10e-9)


def test_on_jeol_a_drift_request_is_refused_not_dropped(tmp_path):
    with pytest.raises(NotImplementedError, match="drift"):
        _pointwise(_jeol_scope(), tmp_path, drift_every=8)


def test_a_grid_outside_the_survey_is_refused_on_the_lut_route(tmp_path):
    with pytest.raises(ValueError, match="leaves the survey field"):
        _pointwise(_jeol_scope(), tmp_path, step_m=40e-9)


def test_other_vendors_keep_park_beam(tmp_path):
    scope = _scope()                     # no VENDOR: the plain mock
    _pointwise(scope, tmp_path)
    assert "park_beam" in _names(scope) and "acquire_ed_at" not in _names(scope)


# --- progress and preview (user, 2026-11-20) -----------------------------------------


def test_progress_is_reported_before_the_first_and_after_every_pattern(tmp_path):
    calls = []
    _run(_scope(), tmp_path, scan_shape=(4, 4), progress=lambda *a: calls.append(a))
    assert calls[0][0] == 1                       # the first pattern is stored before the loop
    assert [c[0] for c in calls] == list(range(1, 17))
    assert all(c[1] == 16 for c in calls)
    assert calls[-1][2] is not None and calls[-1][2] >= 0


def test_a_failing_progress_display_never_stops_the_scan(tmp_path):
    def broken(*args):
        raise RuntimeError("terminal gone")

    result = _run(_scope(), tmp_path, scan_shape=(4, 4), progress=broken)
    assert result.done.all()


class _Files:
    def __init__(self):
        self.offered = None

    def offer_preview(self, image, pixel_size_m=None, **markers):
        self.offered = markers


def test_the_preview_boxes_the_scanned_cells():
    from nimbus.experiments.lut_4dstem.lut_4dstem import _offer_preview
    from nimbus.microscopes.types import HAADFFrame

    survey = HAADFFrame(image=np.zeros((256, 256)), pixel_size_m=1e-9, unit="m")
    rows, cols = grid_px((10, 10), (88, 88, 80, 80), (256, 256))
    files = _Files()
    _offer_preview(files, survey, rows, cols)
    assert files.offered["region_px"] == (88, 88, 80, 80)      # (left, top, width, height)
    assert files.offered["points_px"] is None                  # 100 points: box only


def test_a_small_scan_also_numbers_its_points():
    from nimbus.experiments.lut_4dstem.lut_4dstem import _offer_preview
    from nimbus.microscopes.types import HAADFFrame

    survey = HAADFFrame(image=np.zeros((256, 256)), pixel_size_m=1e-9, unit="m")
    rows, cols = grid_px((4, 4), (88, 88, 80, 80), (256, 256))
    files = _Files()
    _offer_preview(files, survey, rows, cols)
    assert len(files.offered["points_px"]) == 16


def test_the_written_preview_is_not_the_bare_survey(tmp_path):
    from nimbus.experiments.lut_4dstem.lut_4dstem import _offer_preview  # noqa: F401

    result = _run(_scope(), tmp_path, scan_shape=(4, 4), region_px=(40, 40, 80, 80))
    assert (result.directory / "preview.png").exists()


# --- one MDP session across the patterns (2026-11-22) --------------------------------


def test_the_mdp_is_held_once_across_every_pattern(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4))
    names = _names(scope)
    assert names.count("mdp_hold_begin") == 1 and names.count("mdp_hold_end") == 1
    held = [kw["held"] for name, kw in scope.calls if name == "acquire_ed_at"]
    assert len(held) == 16 and all(held)


def test_the_hold_is_released_before_the_haadf_goes_back_and_the_after_check(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4))
    names = _names(scope)
    end = names.index("mdp_hold_end")
    assert end < len(names) - 1 - names[::-1].index("insert_detector")
    assert end < len(names) - 1 - names[::-1].index("acquire_signal_at")


def test_a_stopped_scan_still_releases_the_hold(tmp_path):
    scope = _scope()
    original = scope.acquire_ed_at
    count = {"n": 0}

    def flaky(position, exposure, **kwargs):
        count["n"] += 1
        if count["n"] == 5:
            scope.specimen.flux_per_s = 4e9
        return original(position, exposure, **kwargs)

    scope.acquire_ed_at = flaky
    with pytest.raises(CameraProtectionStop):
        _run(scope, tmp_path, scan_shape=(4, 4))
    assert scope.mdp_held is False and _names(scope).count("mdp_hold_end") == 1


def test_an_old_server_without_the_hold_still_scans_one_session_per_point(tmp_path):
    scope = _scope()
    scope.supports_mdp_hold = False
    with pytest.warns(RuntimeWarning, match="no MDP hold"):
        result = _run(scope, tmp_path, scan_shape=(4, 4), snapshot_camera="detectorext")
    assert result.done.all()
    assert not any(kw["held"] for name, kw in scope.calls if name == "acquire_ed_at")


def test_the_archive_says_how_the_mdp_was_used(tmp_path):
    import zarr

    _run(_scope(), tmp_path, scan_shape=(4, 4))
    (store,) = list(tmp_path.rglob("*.zarr"))
    acq = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]
    value = acq["mdp_session"][...] if "mdp_session" in acq else acq.attrs.get("_field_mdp_session")
    assert str(value) == "held across points"


def test_hold_mdp_false_keeps_one_session_per_point(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4), hold_mdp=False, snapshot_camera="detectorext")
    assert "mdp_hold_begin" not in _names(scope)


def test_a_server_without_the_hold_refuses_the_per_point_sightx_camera(tmp_path):
    from nimbus.experiments.lut_4dstem import CameraCacheUnavailable

    scope = _scope()
    scope.supports_mdp_hold = False
    with pytest.warns(RuntimeWarning, match="no MDP hold"), \
            pytest.raises(CameraCacheUnavailable, match="Re-stage the server"):
        _run(scope, tmp_path, scan_shape=(4, 4))
    assert "acquire_ed_at" not in _names(scope)


# --- held-point options (2026-11-26) -------------------------------------------------


def _acq(tmp_path):
    import zarr

    (store,) = list(tmp_path.rglob("*.zarr"))
    acq = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]

    def field(name):
        value = acq[name][...] if name in acq else acq.attrs.get(f"_field_{name}")
        return value.item() if hasattr(value, "item") else value
    return field


def test_the_scan_asks_the_hold_for_a_short_settle_and_setup_once_by_default(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4))
    (begin,) = [kw for name, kw in scope.calls if name == "mdp_hold_begin"]
    assert begin["point_settle_s"] == 0.1 and begin["setup_once"] is True
    field = _acq(tmp_path)
    assert float(field("mdp_point_settle_s")) == pytest.approx(0.1)
    assert str(field("mdp_point_setup")) == "once per hold"


def test_the_options_can_be_turned_back_off(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4), point_settle_s=None, setup_once=False)
    (begin,) = [kw for name, kw in scope.calls if name == "mdp_hold_begin"]
    assert begin["point_settle_s"] is None and begin["setup_once"] is False
    field = _acq(tmp_path)
    assert float(field("mdp_point_settle_s")) == pytest.approx(0.5)
    assert str(field("mdp_point_setup")) == "every point"


def test_a_server_that_ignores_the_options_is_archived_as_it_ran(tmp_path):
    scope = _scope()
    scope.supports_mdp_hold_options = False
    with pytest.warns(RuntimeWarning, match="ignored the held-point options"):
        result = _run(scope, tmp_path, scan_shape=(4, 4))
    assert result.done.all()
    field = _acq(tmp_path)
    assert np.isnan(float(field("mdp_point_settle_s")))
    assert str(field("mdp_point_setup")) == "every point"


def test_the_jeol_client_warns_when_the_server_reply_lacks_the_options():
    from nimbus.microscopes.jeol import F200Microscope

    class _OldServer:
        def send(self, message):
            self.sent = message
            return {"reply_message": "ok", "reply_data": {"held": True, "lease_s": 30.0}}

    class _NewServer:
        def send(self, message):
            self.sent = message
            return {"reply_message": "ok", "reply_data": {
                "held": True, "lease_s": 30.0, "point_settle_s": message.get("point_settle_s"),
                "setup_once": bool(message.get("setup_once"))}}

    for transport, ignored in ((_OldServer(), True), (_NewServer(), False)):
        microscope = F200Microscope.__new__(F200Microscope)
        microscope._transport = transport
        microscope.declared_capabilities = {"external_scan_controller": True}
        microscope.undetermined_capabilities = {}
        if ignored:
            with pytest.warns(RuntimeWarning, match="ignored the held-point options"):
                reply = microscope.mdp_hold_begin(30.0, point_settle_s=0.1, setup_once=True)
        else:
            reply = microscope.mdp_hold_begin(30.0, point_settle_s=0.1, setup_once=True)
        assert transport.sent["point_settle_s"] == 0.1 and transport.sent["setup_once"] is True
        assert reply.get("options_ignored", False) is ignored
        assert microscope.mdp_hold_reply is reply


# --- an operator's stop (2026-11-26) --------------------------------------------------


def _stop_after(scope, n):
    def stop():
        return sum(1 for name, _ in scope.calls if name == "acquire_ed_at") >= n
    return stop


def test_a_stop_request_ends_the_scan_cleanly_after_the_pattern_in_hand(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, scan_shape=(4, 4), stop_requested=_stop_after(scope, 5))
    assert result.stopped and int(result.done.sum()) == 5
    assert scope.mdp_held is False and scope.haadf_inserted is True
    names = _names(scope)
    assert names.index("mdp_hold_end") < len(names) - 1 - names[::-1].index("insert_detector")
    assert any("stopped by the operator after 5 of 16" in n for n in result.notes)


def test_a_stopped_run_is_archived_incomplete_with_its_hold_checks(tmp_path):
    import json

    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4), stop_requested=_stop_after(scope, 5))
    (manifest,) = list(tmp_path.rglob("run.json"))
    record = json.loads(manifest.read_text())
    assert record["complete"] is False
    field = _acq(tmp_path)
    assert field("hold_correlation") is not None        # cube.save ran on the stop
    assert "stopped by the operator" in str(field("notes"))


def test_a_flag_that_raises_does_not_stop_the_scan(tmp_path):
    scope = _scope()

    def broken():
        raise RuntimeError("flag broke")

    result = _run(scope, tmp_path, scan_shape=(4, 4), stop_requested=broken)
    assert not result.stopped and result.done.all()


def test_the_manifest_gets_the_start_time_vendor_model_and_note(tmp_path):
    import json

    _run(_scope(), tmp_path, scan_shape=(4, 4), note="a held-session check")
    (manifest,) = list(tmp_path.rglob("run.json"))
    record = json.loads(manifest.read_text())
    assert record["note"] == "a held-session check"
    assert record["started_utc"] and record["vendor"] and record["instrument_model"]


def _catalog(monkeypatch):
    """A configured catalog that records deposits instead of making them."""
    from nimbus.catalog import CatalogConfig
    from nimbus.runs import storage

    deposited = []
    monkeypatch.setattr(CatalogConfig, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(storage, "deposit_run", lambda directory, **kw: deposited.append(
        kw["run_id"]) or {"identifier": "rec-" + kw["run_id"], "error": None})
    return deposited


def test_an_incomplete_run_is_deposited_only_if_the_operator_says_so(tmp_path, monkeypatch):
    import json

    deposited = _catalog(monkeypatch)
    asked = []
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4), stop_requested=_stop_after(scope, 3),
         deposit_incomplete=lambda archive: asked.append(archive.run_id) or False)
    assert len(asked) == 1 and deposited == []
    (manifest,) = list(tmp_path.rglob("run.json"))
    deposit = json.loads(manifest.read_text())["deposit"]
    assert deposit["identifier"] is None and "nimbus deposit" in deposit["skipped"]

    scope = _scope()
    _run(scope, tmp_path / "yes", scan_shape=(4, 4), stop_requested=_stop_after(scope, 3),
         deposit_incomplete=lambda archive: True)
    assert len(deposited) == 1


def test_a_finished_run_is_deposited_without_asking(tmp_path, monkeypatch):
    deposited = _catalog(monkeypatch)
    asked = []
    _run(_scope(), tmp_path, scan_shape=(4, 4),
         deposit_incomplete=lambda archive: asked.append(1) or False)
    assert asked == [] and len(deposited) == 1


def test_without_a_policy_an_incomplete_run_is_still_deposited_as_before(tmp_path, monkeypatch):
    deposited = _catalog(monkeypatch)
    scope = _scope()
    _run(scope, tmp_path, scan_shape=(4, 4), stop_requested=_stop_after(scope, 3))
    assert len(deposited) == 1


# --- the survey smoothing is scipy's filter, without scipy ---------------------


@pytest.mark.parametrize("shape", [(64, 64), (37, 51), (5, 9)])
def test_the_survey_smoothing_matches_scipy(shape):
    """``_smoothed`` replaced ``scipy.ndimage.gaussian_filter(image, 2.0)``.

    It is on the acquisition path (it picks the targeting points), so it must
    not need the ``analysis`` extra; and the targets picked on the column must
    not move because of the swap. A 5x9 image is smaller than the kernel, which
    exercises reflection more than once.
    """
    gaussian_filter = pytest.importorskip("scipy.ndimage").gaussian_filter
    from nimbus.experiments.lut_4dstem.lut_4dstem import _smoothed

    image = np.random.default_rng(7).random(shape) * 4095
    assert np.allclose(_smoothed(image), gaussian_filter(image, 2.0), rtol=0, atol=1e-9)


def test_the_acquisition_module_does_not_import_scipy():
    import ast
    import pathlib

    import nimbus.experiments.lut_4dstem.lut_4dstem as module

    tree = ast.parse(pathlib.Path(module.__file__).read_text())
    names = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not any(n.split(".")[0] == "scipy" for n in names)


# --- the bright-field circle follows the beam (2026-12-11) -------------------------


def _disc_frame(shape, centre, diameter, height=1000.0, offset=40.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    frame = np.full(shape, offset)
    frame[np.hypot(yy - centre[0], xx - centre[1]) <= diameter / 2] += height
    return frame


@pytest.mark.parametrize("centre, diameter", [((600.3, 421.7), 25.0),   # quasi-parallel spot
                                              ((300.0, 700.0), 6.0),    # smaller than a block
                                              ((512.0, 500.0), 300.0)]) # convergent disc
def test_the_brightest_disc_is_found_wherever_the_descan_put_it(centre, diameter):
    from nimbus.experiments.lut_4dstem.lut_4dstem import bright_disc_centre

    frame = _disc_frame((1024, 1024), centre, diameter)
    got = bright_disc_centre(frame, diameter)
    assert got == pytest.approx(centre, abs=1.0)


def test_the_brightest_disc_wins_over_a_dimmer_bragg_disc():
    from nimbus.experiments.lut_4dstem.lut_4dstem import bright_disc_centre

    frame = _disc_frame((512, 512), (200.0, 200.0), 20.0, height=300.0)
    frame += _disc_frame((512, 512), (280.0, 260.0), 20.0, height=900.0, offset=0.0)
    assert bright_disc_centre(frame, 20.0) == pytest.approx((280.0, 260.0), abs=1.0)


@pytest.mark.parametrize("r_df, r_bf, expected", [(0.9, None, 0.9),     # convergent: DF carries it
                                                  (0.3, -0.63, 0.63),   # 2026-12-10, quasi-parallel
                                                  (None, -0.7, 0.7),
                                                  (0.1, 0.05, 0.1),     # a beam that wandered
                                                  (None, None, None)])
def test_either_virtual_image_following_the_survey_is_enough(r_df, r_bf, expected):
    from nimbus.experiments.lut_4dstem.lut_4dstem import hold_score

    assert hold_score(r_df, r_bf) == (pytest.approx(expected) if expected is not None else None)


def test_the_circle_centre_is_archived_per_point(tmp_path):
    result = _run(_scope(), tmp_path)
    import h5py

    with h5py.File(result.directory / "acquisition.nxs", "r") as f:
        acq = f["entry/measurement/event_00000/diffraction_4d/acquisition"]
        centres = acq["bright_field_centre_px"][()]
        assert "hold_correlation_bf" in acq
    assert centres.shape == (12, 12, 2) and np.isfinite(centres).all()
    assert result.hold_correlation_bf is not None


# --- a failed targeting check says what to change (2026-12-11) ----------------------


def _edge_survey():
    survey = np.full((256, 256), 3000.0)
    yy, xx = np.mgrid[0:256, 0:256]
    survey[xx + yy > 400] = 200.0                       # vacuum in the bottom-right corner
    return survey


def test_a_grid_that_misses_the_dark_area_is_named_as_the_cause():
    from nimbus.experiments.lut_4dstem.lut_4dstem import targeting_hint

    # 2026-12-10: region 32,32,192,192 left the corner vacuum out.
    targets = {"dark": {"survey_value": 2700.0}, "bright": {"survey_value": 3000.0}}
    hint = targeting_hint(_edge_survey(), targets)
    assert "the grid has little contrast" in hint and "--region" in hint


def test_a_grid_with_the_contrast_points_at_the_mdp():
    from nimbus.experiments.lut_4dstem.lut_4dstem import targeting_hint

    targets = {"dark": {"survey_value": 210.0}, "bright": {"survey_value": 2990.0}}
    assert "MDP" in targeting_hint(_edge_survey(), targets)


def test_the_camera_s_own_exposure_is_archived_and_said_out_loud(tmp_path):
    # 2026-12-10: asked 0.01 s, TVCAM_B exposed 51.7 ms; the run archived 0.01 s.
    import dataclasses

    import h5py

    scope = _scope()
    plain = scope.acquire_ed_at

    def quantised(*args, **kwargs):
        held = plain(*args, **kwargs)
        return dataclasses.replace(held, frame=dataclasses.replace(held.frame, exposure_s=0.0517))

    scope.acquire_ed_at = quantised
    with pytest.warns(RuntimeWarning, match="the camera exposed 51.7 ms"):
        result = _run(scope, tmp_path, ed_exposure=0.01)
    assert any("exposed 51.7 ms" in n for n in result.notes)
    with h5py.File(result.directory / "acquisition.nxs", "r") as f:
        acq = f["entry/measurement/event_00000/diffraction_4d/acquisition"]
        assert acq["exposure_s"][()] == pytest.approx(0.0517)
        assert acq["exposure_requested_s"][()] == pytest.approx(0.01)
        rate, peak = acq["peak_counts_per_s"][()], acq["peak_counts"][()]
    assert np.nanmedian(rate / peak) == pytest.approx(1 / 0.0517)


def test_a_scan_the_disk_cannot_hold_is_refused_after_the_first_pattern(tmp_path, monkeypatch):
    # 2026-12-11: --max-gb lets the limit rise, so the disk itself is checked.
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10, 10, 0))
    scope = _scope()
    with pytest.raises(ValueError, match="GB free"):
        _run(scope, tmp_path)
    assert _names(scope).count("acquire_ed_at") == 1
