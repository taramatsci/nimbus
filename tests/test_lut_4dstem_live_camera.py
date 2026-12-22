"""Held LUT points, 2026-11-29: cached reads, a live camera and its carry-over check.

Both options are off by default and unverified on the column. A live camera
is used only after the carry-over check passes; anything else falls back to
the per-point camera and says so.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import run_lut_4dstem
from nimbus.experiments.lut_4dstem.lut_4dstem import (
    CARRY_OVER_MIN_SCORE,
    SYNC_SCHEME,
    carry_over_scores,
    judge_carry_over,
)
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261118-01"


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    for name in ("NIMBUS_CATALOG_HOST", "NIMBUS_CATALOG_PAT"):
        monkeypatch.delenv(name, raising=False)


def _scope(lag=0):
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.live_camera_lag = lag
    return scope


def _run(scope, tmp_path, **kwargs):
    args = dict(sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05, survey_dwell=1e-6,
                survey_shape=(200, 200), ed_image_size=3, ed_binning=2, data_root=tmp_path,
                detector_settle_s=0.0)
    args.update(kwargs)
    return run_lut_4dstem(scope, **args)


def _acq(tmp_path):
    import zarr

    (store,) = list(tmp_path.rglob("*.zarr"))
    acq = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]

    def field(name):
        value = acq[name][...] if name in acq else acq.attrs.get(f"_field_{name}")
        return value.item() if hasattr(value, "item") else value
    return field


def _holds(scope):
    return [kw for name, kw in scope.calls if name == "mdp_hold_begin"]


# --- the score -----------------------------------------------------------------------


def test_a_frame_of_its_own_point_scores_half_and_a_lagged_one_minus_half():
    rng = np.random.default_rng(0)
    a, b = np.full((32, 32), 100.0), np.full((32, 32), 100.0)
    a[8:12, 8:12] += 400.0                        # what differs between the points
    b[20:24, 20:24] += 400.0
    noisy = lambda img: rng.poisson(img).astype(float)  # noqa: E731
    templates_a, templates_b = [noisy(a), noisy(a)], [noisy(b), noisy(b)]
    labels = ["A", "B"] * 4
    own = [noisy(a if k == "A" else b) for k in labels]
    lagged = [noisy(b if k == "A" else a) for k in labels]
    assert np.allclose(carry_over_scores(templates_a, templates_b, labels, own), 0.5, atol=0.05)
    assert np.allclose(carry_over_scores(templates_a, templates_b, labels, lagged), -0.5,
                       atol=0.05)


def test_the_direct_beam_shared_by_both_points_does_not_hide_the_difference():
    """On Au the direct beam dominates every frame; a correlation reads ~1."""
    a = np.zeros((32, 32))
    a[14:18, 14:18] = 1e5
    b = a.copy()
    a[2, 2], b[29, 29] = 50.0, 50.0
    scores = carry_over_scores([a, a], [b, b], ["A", "B"], [b, a])
    assert scores == pytest.approx([-0.5, -0.5])


def test_the_verdicts():
    assert judge_carry_over([0.5, 0.48, 0.51]) == "pass"
    assert judge_carry_over([0.5, -0.5, -0.49, -0.5]) == "carry-over"
    assert judge_carry_over([0.5, 0.1, 0.4]) == "inconclusive"
    assert judge_carry_over([]) == "inconclusive"
    assert judge_carry_over([CARRY_OVER_MIN_SCORE]) == "pass"


# --- the scan ------------------------------------------------------------------------


def test_by_default_the_camera_starts_per_point_and_the_run_says_how_it_was_synced(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path)
    assert result.carry_over is None
    assert [h["camera_live"] for h in _holds(scope)] == [False]
    field = _acq(tmp_path)
    assert str(field("camera_mode")).startswith("started and stopped per point")
    assert str(field("mdp_reads")) == "every point"
    assert str(field("synchronisation")) == SYNC_SCHEME and "no hardware trigger" in SYNC_SCHEME


def test_a_live_camera_whose_lag_the_discard_covers_is_used(tmp_path):
    scope = _scope(lag=1)
    result = _run(scope, tmp_path, camera_live=True, discard_frames=1, cache_reads=True)
    assert result.done.all()
    assert result.carry_over["verdict"] == "pass"
    assert min(result.carry_over["scores"]) > 0.4
    # templates (camera per point), the check (live), then the scan (live)
    assert [h["camera_live"] for h in _holds(scope)] == [False, True, True]
    field = _acq(tmp_path)
    assert str(field("camera_mode")) == "live across the hold, 1 frame(s) discarded per point"
    assert str(field("mdp_reads")) == "cached per hold, refreshed every 25 points"
    assert json.loads(str(field("carry_over_check")))["verdict"] == "pass"
    assert not any("live camera NOT used" in n for n in result.notes)


def test_a_live_camera_that_lags_falls_back_to_the_per_point_camera(tmp_path):
    scope = _scope(lag=1)
    result = _run(scope, tmp_path, camera_live=True, discard_frames=0)
    assert result.done.all()
    assert result.carry_over["verdict"] == "carry-over"
    assert float(np.median(result.carry_over["scores"])) < -0.4
    assert [h["camera_live"] for h in _holds(scope)] == [False, True, False]
    assert any("live camera NOT used" in n for n in result.notes)
    assert str(_acq(tmp_path)("camera_mode")).startswith("started and stopped per point")


def test_a_server_without_the_options_falls_back_and_says_why(tmp_path):
    scope = _scope()
    scope.supports_camera_hold_options = False
    with pytest.warns(RuntimeWarning, match="cached-reads / live-camera"):
        result = _run(scope, tmp_path, camera_live=True, cache_reads=True,
                      snapshot_camera="detectorext")
    assert result.done.all()
    assert result.carry_over["verdict"] == "inconclusive"
    assert "predates" in result.carry_over["why"]
    field = _acq(tmp_path)
    assert str(field("camera_mode")).startswith("started and stopped per point")
    assert str(field("mdp_reads")) == "every point"


def test_a_live_camera_without_a_hold_is_not_used(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, camera_live=True, hold_mdp=False,
                  snapshot_camera="detectorext")
    assert result.carry_over is None
    assert any("the hold was off" in n for n in result.notes)
    assert not any(h["camera_live"] for h in _holds(scope))


def test_the_jeol_client_warns_when_the_server_ignores_the_camera_options():
    from nimbus.microscopes.jeol import F200Microscope

    class _OldServer:
        def send(self, message):
            self.sent = message
            return {"reply_message": "ok", "reply_data": {
                "held": True, "lease_s": 30.0, "point_settle_s": 0.1, "setup_once": True}}

    microscope = F200Microscope.__new__(F200Microscope)
    microscope._transport = _OldServer()
    microscope.declared_capabilities = {"external_scan_controller": True}
    microscope.undetermined_capabilities = {}
    with pytest.warns(RuntimeWarning, match="cached-reads / live-camera"):
        reply = microscope.mdp_hold_begin(30.0, cache_reads=True, camera_live=True,
                                          discard_frames=2)
    sent = microscope._transport.sent
    assert sent["cache_reads"] is True and sent["camera_live"] is True
    assert sent["discard_frames"] == 2
    assert reply["camera_live"] is False and reply["camera_options_ignored"] is True


def test_the_jeol_client_sends_nothing_new_by_default():
    from nimbus.microscopes.jeol import F200Microscope

    class _Server:
        def send(self, message):
            self.sent = message
            return {"reply_message": "ok", "reply_data": {"held": True}}

    microscope = F200Microscope.__new__(F200Microscope)
    microscope._transport = _Server()
    microscope.declared_capabilities = {"external_scan_controller": True}
    microscope.undetermined_capabilities = {}
    microscope.mdp_hold_begin(30.0)
    assert not {"cache_reads", "camera_live", "discard_frames"} & set(microscope._transport.sent)


# --- the command ---------------------------------------------------------------------

ARGS = ["--sample-id", "fkf-au-20261119-01", "--scan-shape", "4x4", "--step-m", "10e-9",
        "--exposure", "3/58", "--survey-shape", "200x200", "--image-size", "3",
        "--binning", "2"]


def test_the_plan_names_the_reads_and_the_camera(capsys):
    from nimbus.tools import lut_4dstem as cli

    cli.main(ARGS + ["--camera-cache"], microscope=_scope(), ask=lambda prompt: "no")
    out = capsys.readouterr().out
    assert "reads       : every point" in out and "SIGHTX LIVE CACHE" in out
    cli.main(ARGS + ["--no-camera-cache"], microscope=_scope(), ask=lambda prompt: "no")
    assert "started and stopped per point" in capsys.readouterr().out
    cli.main(ARGS + ["--cache-reads", "--no-camera-cache", "--camera-live",
                     "--discard-frames", "2"],
             microscope=_scope(), ask=lambda prompt: "no")
    out = capsys.readouterr().out
    assert "once per hold" in out and "LIVE across the hold, 2 frame(s)" in out


@pytest.mark.parametrize("extra, why", [
    (["--camera-live", "--discard-frames", "6"], "--discard-frames"),
    (["--camera-live", "--no-mdp-hold"], "--no-mdp-hold"),
])
def test_bad_live_camera_flags_are_refused_before_the_plan(extra, why, capsys):
    from nimbus.tools import lut_4dstem as cli

    assert cli.main(ARGS + extra, microscope=_scope(), ask=lambda prompt: "scan") == 2
    out = capsys.readouterr().out
    assert "refused" in out and why in out and "Type 'scan'" not in out


def test_a_live_scan_reports_its_carry_over_check(tmp_path, monkeypatch, capsys):
    from nimbus.tools import lut_4dstem as cli

    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    assert cli.main(ARGS + ["--camera-live"], microscope=_scope(lag=1),
                    ask=lambda prompt: "scan") == 0
    assert "carry-over check: pass" in capsys.readouterr().out


# --- LUT offset stepping (2026-12-14) ------------------------------------------------


def test_by_default_each_point_loads_its_own_table(tmp_path):
    scope = _scope()
    _run(scope, tmp_path)
    assert [h["lut_offset_stepping"] for h in _holds(scope)] == [False]
    assert str(_acq(tmp_path)("mdp_beam_positioning")) == "lookup table per point"


def test_offset_stepping_is_asked_of_the_hold_and_archived(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, lut_offset_stepping=True)
    assert result.done.all()
    assert [h["lut_offset_stepping"] for h in _holds(scope)] == [True]
    field = _acq(tmp_path)
    assert str(field("mdp_beam_positioning")) == "centre table once, LUT offset per point"
    assert not result.lut_moved.any()


def test_the_carry_over_check_runs_its_live_hold_with_offset_stepping(tmp_path):
    """The templates are placed by a table per point; the live hold as the scan runs."""
    scope = _scope(lag=1)
    result = _run(scope, tmp_path, camera_live=True, discard_frames=1,
                  lut_offset_stepping=True)
    assert result.carry_over["verdict"] == "pass"
    assert [(h["camera_live"], h["lut_offset_stepping"]) for h in _holds(scope)] == [
        (False, False), (True, True), (True, True)]


def test_a_refused_offset_stepping_is_archived_with_the_reason(tmp_path):
    scope = _scope()
    scope.lut_offset_refusal = "the controller's LUT read-back has no LUTOffset"
    with pytest.warns(RuntimeWarning, match="refused LUT offset stepping"):
        result = _run(scope, tmp_path, lut_offset_stepping=True)
    assert result.done.all()
    field = _acq(tmp_path)
    assert str(field("mdp_beam_positioning")) == "lookup table per point"
    assert "no LUTOffset" in str(field("mdp_lut_offset_refused"))


def test_a_server_older_than_offset_stepping_warns_and_loads_tables(tmp_path):
    scope = _scope()
    scope.supports_lut_offset_stepping = False
    with pytest.warns(RuntimeWarning, match="ignored LUT offset stepping"):
        result = _run(scope, tmp_path, lut_offset_stepping=True)
    assert result.done.all()
    field = _acq(tmp_path)
    assert str(field("mdp_beam_positioning")) == "lookup table per point"
    assert "predates" in str(field("mdp_lut_offset_refused"))



def test_an_offset_that_changed_during_the_exposure_marks_the_point_moved(tmp_path):
    """With offset stepping the Position is the centre table's and never changes:
    only the offset read-back can show a beam that moved during the pattern."""
    scope = _scope()
    original = scope.acquire_ed_at
    count = {"n": 0}

    def drifting(position, *args, **kwargs):
        held = original(position, *args, **kwargs)
        if held.beam.get("positioning") == "lut_offset":
            count["n"] += 1
            if count["n"] == 3:
                x, y = held.beam["lut_offset_before"]
                held.beam["lut_offset_after"] = [x + 0.05, y]
        return held

    scope.acquire_ed_at = drifting
    result = _run(scope, tmp_path, lut_offset_stepping=True)
    assert int(result.lut_moved.sum()) == 1
    assert any("LUT read-back changed during 1" in n for n in result.notes)


# --- discard frames chosen by nimbus (2026-12-15) -------------------------------------


def test_auto_uses_no_discard_when_the_first_frame_is_clean(tmp_path):
    scope = _scope(lag=0)
    result = _run(scope, tmp_path, camera_live=True, cache_reads=True,
                      snapshot_camera="detectorext")
    co = result.carry_over
    assert co["chosen_by"] == "auto" and co["verdict"] == "pass"
    assert co["discard_frames"] == 0 and len(co["attempts"]) == 1
    assert str(_acq(tmp_path)("camera_mode")) == "live across the hold, 0 frame(s) discarded per point"
    assert any("chosen by nimbus: 0 frame(s)" in n for n in result.notes)


def test_auto_tries_the_next_count_when_the_first_frame_lags(tmp_path):
    scope = _scope(lag=1)
    result = _run(scope, tmp_path, camera_live=True)
    co = result.carry_over
    assert [t["discard_frames"] for t in co["attempts"]] == [0, 1]
    assert co["attempts"][0]["verdict"] == "carry-over"
    assert co["verdict"] == "pass" and co["discard_frames"] == 1
    # templates, one live check per count tried, then the scan (live)
    assert [h["camera_live"] for h in _holds(scope)] == [False, True, True, True]
    assert [h.get("discard_frames") for h in _holds(scope)][1:] == [0, 1, 1]
    assert json.loads(str(_acq(tmp_path)("carry_over_check")))["attempts"][0]["verdict"] \
        == "carry-over"


def test_auto_falls_back_to_the_per_point_camera_when_no_count_passes(tmp_path):
    scope = _scope(lag=3)
    result = _run(scope, tmp_path, camera_live=True)
    co = result.carry_over
    assert [t["discard_frames"] for t in co["attempts"]] == [0, 1, 2]
    assert co["verdict"] != "pass" and co["discard_frames"] is None
    assert any("live camera NOT used" in n for n in result.notes)
    assert any("none passed" in n for n in result.notes)
    assert str(_acq(tmp_path)("camera_mode")).startswith("started and stopped per point")


def test_an_operator_count_is_checked_alone(tmp_path):
    scope = _scope(lag=1)
    result = _run(scope, tmp_path, camera_live=True, discard_frames=2)
    co = result.carry_over
    assert co["chosen_by"] == "operator" and [t["discard_frames"] for t in co["attempts"]] == [2]
    assert co["discard_frames"] == 2


@pytest.mark.parametrize("bad", [-1, 6, "two", 1.5])
def test_a_bad_discard_count_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="discard_frames"):
        _run(_scope(), tmp_path, camera_live=True, discard_frames=bad)


def test_the_residual_ratio_is_one_for_a_clean_frame_and_large_for_a_mixed_one():
    from nimbus.experiments.lut_4dstem.lut_4dstem import residual_ratios

    rng = np.random.default_rng(1)
    shape = (64, 64)
    a, b, parked = (rng.uniform(50, 150, shape) for _ in range(3))

    def shot(mean):
        return rng.poisson(mean).astype(float)

    ta, tb = [shot(a), shot(a)], [shot(b), shot(b)]
    clean = [shot(a) for _ in range(20)]
    assert abs(np.mean(residual_ratios(ta, tb, ["A"] * 20, clean)) - 1.0) < 0.1
    # a frame half exposed at a third position, which the A/B score cannot see
    mixed = [shot(0.5 * a + 0.5 * parked)]
    assert residual_ratios(ta, tb, ["A"], mixed)[0] > 2
