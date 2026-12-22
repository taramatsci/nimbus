"""SightX's live image cache as the camera route of a held 4D-STEM scan (2026-12-16).

On the F200 ``snapshot_rawdata()`` stalled for 30 s in 8 of 1792 calls and the
cache in 0 of 6003 frames. On the column with the MDP held (2026-12-17) it
passed at 51.7 ms and was refused by the counts check at 17.2 and 103.4 ms.
2026-12-21: the counts check and the fallback are gone; SightX is the only
camera route of a cache scan, and its check compares cache frames with cache
templates.
"""

from __future__ import annotations

import numpy as np
import pytest

zmq = pytest.importorskip("zmq", reason="the server module imports pyzmq")

from nimbus.experiments.lut_4dstem import (  # noqa: E402
    CameraCacheUnavailable,
    CameraCarryOverError,
    exposure_in_steps,
)
from nimbus.experiments.lut_4dstem.lut_4dstem import (  # noqa: E402
    CACHE_TEMPLATE_DISCARD_FRAMES,
    CACHE_TEMPLATE_SETTLE_S,
    SYNC_SCHEME_CACHE,
)
from nimbus.servers.jeol.server import _READ_ONLY, JEOLControl, _dispatch  # noqa: E402
from tests.test_jeol_ed_at import _control  # noqa: E402
from tests.test_lut_4dstem_live_camera import (  # noqa: E402,F401
    _acq,
    _holds,
    _no_catalog,
    _run,
    _scope,
)

# --- the server, against a fake SightX -------------------------------------------------


class _SightX:
    """A camera whose cached frame advances every ``polls_per_frame`` looks."""

    def __init__(self, log, polls_per_frame=2):
        self.log, self.polls_per_frame = log, polls_per_frame
        self.connected, self.frozen, self.polls = True, False, 0
        self.livestart_reply = {"status": "OK"}
        self.returned = []

    def check_connection(self):
        return self.connected

    def start_accumulate_image_cache(self):
        self.log.append("cache_on")
        return {"status": "OK"}

    def stop_accumulate_image_cache(self):
        self.log.append("cache_off")
        return {"status": "OK"}

    def Detector(self, name):  # noqa: N802 - PyJEM's name
        self.opened = name
        return self

    def livestart(self):
        self.log.append("sightx_livestart")
        return self.livestart_reply

    def livestop(self):
        self.log.append("sightx_livestop")
        return {"status": "OK"}

    def set_exposuretime_value(self, value):
        self.log.append("set_exposure")

    def get_detectorsetting(self):
        return {"OutputImageInformation": {"ImageSize": {"Width": 4, "Height": 4}}}

    def get_image_cache(self):
        if self.frozen:
            return b"\x01\x00" * 16
        number = self.polls // self.polls_per_frame
        self.polls += 1
        self.returned.append(number)
        return np.full(16, number, dtype="<u2").tobytes()


def _cache_control(**kwargs):
    control = _control()
    control.sightx = _SightX(control.log, **kwargs)
    control.sightx_camera_name = "bottomCCD"
    control._import_sightx = lambda: control.sightx
    control._exposure_readback_us = lambda settings, name: 50_000.0
    control.CAMERA_CACHE_POLL_S = 0.0
    return control


def _begin(control, discard=1):
    return control.mdp_hold_begin(lease_s=60, camera_live=True, camera_cache=True,
                                  discard_frames=discard)


def test_frames_come_from_the_cache_filed_under_the_calibrated_camera_name():
    control = _cache_control()
    reply = _begin(control)
    assert reply["camera_cache"] is True and reply["sightx_camera_name"] == "bottomCCD"
    out = control.acquire_ed_at(0.25, -0.5, 0.05, samples=4)
    assert out["camera_name"] == "TVCAM_B"          # what the ED calibrations are keyed by
    assert out["beam"]["camera_route"] == "sightx_cache"
    assert out["beam"]["sightx_camera_name"] == control.sightx.opened == "bottomCCD"
    assert "camera" not in control.log              # the snapshot route was not used
    names = [n for n, _ in out["beam"]["calls_s"]]
    assert "camera.cache_wait" in names and "camera.snapshot" not in names
    control.mdp_hold_end()


@pytest.mark.parametrize("discard", [1, 2, 3])
def test_the_kept_frame_is_newer_than_the_one_cached_on_arrival_by_the_skips(discard):
    control = _cache_control()
    _begin(control, discard)
    control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)      # the first point also drains 2 more
    start = len(control.sightx.returned)
    image = control.acquire_ed_at(0.1, 0.0, 0.05, samples=2)["image"]
    on_arrival = control.sightx.returned[start]
    assert int(image[0, 0]) == on_arrival + discard + 1
    control.mdp_hold_end()


def test_the_camera_is_set_up_once_and_everything_is_undone_in_order():
    control = _cache_control()
    _begin(control)
    for x in (0.0, 0.1, 0.2):
        control.acquire_ed_at(x, 0.0, 0.05, samples=2)
    control.mdp_hold_end()
    log = control.log
    for once in ("sightx_livestart", "cache_on", "set_exposure", "cache_off", "sightx_livestop"):
        assert log.count(once) == 1, once
    assert log.index("cache_off") < log.index("sightx_livestop") < log.index("mdp_off")


def test_a_frozen_cache_ends_the_point_quickly_and_the_release_still_runs():
    control = _cache_control()
    _begin(control)
    control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)
    control.sightx.frozen = True
    control.CAMERA_CACHE_WAIT_S = -0.45               # plus ten 50 ms exposures: 50 ms
    with pytest.raises(RuntimeError, match="no new frame from SightX"):
        control.acquire_ed_at(0.1, 0.0, 0.05, samples=2)
    control.mdp_hold_end()
    assert control.log[-3:] == ["cache_off", "sightx_livestop", "mdp_off"]


def test_an_in_band_error_is_never_decoded_as_a_frame():
    control = _cache_control()
    _begin(control)
    control.CAMERA_CACHE_WAIT_S = -0.45
    control.sightx.get_image_cache = lambda: {"status": "Select Detector is not Active!"}
    with pytest.raises(RuntimeError, match="not Active"):
        control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)
    control.mdp_hold_end()


def test_a_refused_livestart_still_stops_the_camera():
    control = _cache_control()
    _begin(control)
    control._require_ok = JEOLControl._require_ok      # the shared fake accepts anything
    control.sightx.livestart_reply = {"status": "FAILED"}
    with pytest.raises(RuntimeError, match="refused"):
        control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)
    control.mdp_hold_end()
    assert "sightx_livestop" in control.log


def _closed(control):
    control.sightx.connected = False


def _undeclared(control):
    control.sightx_camera_name = None


def _offline(control):
    control.offline = True


def _not_importable(control):
    def fail():
        raise ImportError("no sightx")
    control._import_sightx = fail


@pytest.mark.parametrize("break_it, reason", [
    (_closed, "Open SightX"), (_undeclared, "--sightx-camera"), (_offline, "--offline"),
    (_not_importable, "not importable")])
def test_an_unavailable_cache_is_explained_and_no_session_opens(break_it, reason):
    control = _cache_control()
    break_it(control)
    status = control.check_camera_cache()
    assert status["available"] is False and reason in status["reason"]
    with pytest.raises(RuntimeError, match=reason):
        _begin(control)
    assert "mdp_on" not in control.log


def test_the_cache_needs_the_live_camera_and_a_skipped_frame():
    control = _cache_control()
    with pytest.raises(ValueError, match="camera_live"):
        control.mdp_hold_begin(lease_s=60, camera_cache=True)
    with pytest.raises(ValueError, match="at least 1"):
        _begin(control, discard=0)


def test_the_check_is_a_read_and_starts_nothing():
    control = _cache_control()
    out = _dispatch(control, {"type": "check_camera_cache"})
    assert out["reply_data"] == {"available": True, "reason": None, "camera_name": "bottomCCD"}
    assert control.log == [] and "check_camera_cache" in _READ_ONLY


def test_dispatch_passes_the_option():
    control = _cache_control()
    out = _dispatch(control, {"type": "mdp_hold_begin", "lease_s": 60, "camera_live": True,
                              "camera_cache": True, "discard_frames": 2})
    assert out["reply_data"]["camera_cache"] is True
    control.mdp_hold_end()


# --- whole runs on the mock ------------------------------------------------------------


def test_a_run_uses_the_cache_and_the_archive_says_so(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, camera_cache=True, cache_reads=True,
                  lut_offset_stepping=True)
    assert result.done.all()
    co = result.carry_over
    assert co["verdict"] == "pass" and co["camera_route"] == "sightx_cache"
    assert co["discard_frames"] == 5 and "counts_ratio" not in co
    # Templates, the check and the scan: every hold through the cache.
    assert [h["camera_cache"] for h in _holds(scope)] == [True, True, True]
    assert co["template_discard_frames"] == CACHE_TEMPLATE_DISCARD_FRAMES
    assert co["template_settle_s"] == CACHE_TEMPLATE_SETTLE_S
    field = _acq(tmp_path)
    assert field("camera_mode").startswith("SightX live cache (bottomCCD)")
    assert field("synchronisation") == SYNC_SCHEME_CACHE


def test_without_the_option_nothing_asks_for_the_cache(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, camera_live=True, snapshot_camera="detectorext")
    assert not any(h["camera_cache"] for h in _holds(scope))
    assert not any(name == "check_camera_cache" for name, _ in scope.calls)


def test_sightx_closed_refuses_before_anything_moves_or_is_written(tmp_path):
    scope = _scope()
    scope.camera_cache_refusal = "SightX does not answer"
    with pytest.raises(CameraCacheUnavailable, match="SightX does not answer"):
        _run(scope, tmp_path, camera_cache=True)
    assert [name for name, _ in scope.calls] == ["check_camera_cache"]
    assert not list(tmp_path.rglob("*"))


def test_auto_discards_five_and_the_check_runs_at_five_only(tmp_path):
    # 2026-12-22: at 1 and 2 discards the frames held a ghost of the previous
    # point that the check passed; 5 matched the per-point camera.
    result = _run(_scope(lag=2), tmp_path, camera_cache=True)
    assert [t["discard_frames"] for t in result.carry_over["attempts"]] == [5]
    assert result.carry_over["discard_frames"] == 5 and result.done.all()




def test_counts_on_another_scale_than_the_snapshot_do_not_change_the_route(tmp_path):
    # 2026-12-21: x0.655 at 2/58 sent the scan to the snapshot camera.
    scope = _scope()
    scope.camera_cache_transform = lambda image: np.asarray(image) * 2
    result = _run(scope, tmp_path, camera_cache=True)
    assert result.carry_over["verdict"] == "pass" and result.done.all()
    assert all(h["camera_cache"] for h in _holds(scope))
    assert not any("NOT used" in n for n in result.notes)
    assert _acq(tmp_path)("camera_mode").startswith("SightX live cache")


def test_the_templates_wait_for_the_beam_and_the_scan_keeps_its_own_settle(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, camera_cache=True, point_settle_s=0.1)
    template, *rest = _holds(scope)
    assert template["discard_frames"] == CACHE_TEMPLATE_DISCARD_FRAMES
    assert template["point_settle_s"] == CACHE_TEMPLATE_SETTLE_S
    assert [h["point_settle_s"] for h in rest] == [0.1, 0.1]


def test_a_cache_that_lags_past_every_count_refuses_and_never_falls_back(tmp_path):
    scope = _scope(lag=4)                 # the templates (5 discards) are clean; 2 lag
    with pytest.raises(CameraCarryOverError, match="lag their point"):
        _run(scope, tmp_path, camera_cache=True, discard_frames=2)
    assert not any(not h["camera_cache"] for h in _holds(scope))
    assert scope.haadf_inserted and not scope.mdp_held
    assert scope._ed_at_calls == 4 + 1 * 8           # templates and the check, no pattern


def test_an_inconclusive_check_runs_unverified_with_the_most_discards(tmp_path):
    import nimbus.experiments.lut_4dstem.lut_4dstem as mod

    scope = _scope()
    original = mod.judge_carry_over
    mod.judge_carry_over = lambda scores, *args, **kw: "inconclusive"
    try:
        result = _run(scope, tmp_path, camera_cache=True)
    finally:
        mod.judge_carry_over = original
    assert result.done.all() and result.carry_over["discard_frames"] == 5
    assert _holds(scope)[-1]["discard_frames"] == 5 and _holds(scope)[-1]["camera_cache"]
    assert any("NOT verified" in n for n in result.notes)


@pytest.mark.parametrize("seconds, steps", [(1 / 58, 1), (2 / 58, 2), (3 / 58, 3),
                                            (0.0517, 3), (0.017221, 1)])
def test_exposures_on_a_camera_step_are_taken(seconds, steps):
    assert exposure_in_steps(seconds, 1 / 58) == steps


@pytest.mark.parametrize("seconds", [0.01, 0.1, 0.05, 0.0, -1 / 58])
def test_exposures_off_a_step_are_refused_with_the_neighbours(seconds):
    with pytest.raises(ValueError, match="not a whole number of camera steps"):
        exposure_in_steps(seconds, 1 / 58)


def test_an_exposure_off_a_step_refuses_the_run_before_anything_moves(tmp_path):
    scope = _scope()
    with pytest.raises(ValueError, match="2/58 = 0.0345 s or 3/58"):
        _run(scope, tmp_path, camera_cache=True, ed_exposure=0.05,
             ed_exposure_step_s=1 / 58)
    assert scope.calls == [] and not list(tmp_path.rglob("*"))


def test_sightx_lost_mid_scan_keeps_the_patterns_and_the_run_can_be_resumed(tmp_path):
    scope = _scope()
    scope.camera_cache_freezes_at = 4 + 8 + 5        # templates, the check, five patterns
    with pytest.raises(RuntimeError, match="SightX"):
        _run(scope, tmp_path, camera_cache=True)
    assert scope.haadf_inserted and not scope.mdp_held
    (store,) = list(tmp_path.rglob("*.zarr"))
    scope.camera_cache_freezes_at = None
    result = _run(scope, tmp_path, camera_cache=True, resume_from=store)
    assert result.done.all() and result.points_taken == 16 - 5


@pytest.mark.parametrize("kwargs, match", [
    ({"hold_mdp": False}, "hold_mdp"), ({"discard_frames": 0}, "at least 1")])
def test_options_that_cannot_work_together_are_refused(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _run(_scope(), tmp_path, camera_cache=True, **kwargs)


# --- the client, the command line and the staged launcher ------------------------------


def test_the_client_sends_the_option_only_when_asked():
    from tests.test_jeol_hold_offset_client import _client

    c = _client({"held": True, "camera_live": True, "camera_cache": True})
    assert c.mdp_hold_begin(30, camera_live=True, camera_cache=True)["camera_cache"] is True
    assert c.sent[-1][1]["camera_cache"] is True
    c = _client({"held": True})
    assert c.mdp_hold_begin(30)["camera_cache"] is False
    assert "camera_cache" not in c.sent[-1][1]


def test_a_server_older_than_the_cache_is_unavailable_not_an_error():
    from nimbus.microscopes.jeol.base import JEOLMicroscopeBase
    from nimbus.microscopes.server_build import StaleServerError

    class Old:
        def _call(self, name, **fields):
            raise StaleServerError(name)

    status = JEOLMicroscopeBase.check_camera_cache(Old())
    assert status["available"] is False and "re-stage" in status["reason"]


CLI_ARGS = ["--sample-id", "fkf-au-20261118-01", "--scan-shape", "4x4", "--exposure", "3/58",
            "--survey-shape", "200x200", "--image-size", "3", "--binning", "2"]


def test_the_command_line_runs_it_and_says_so(tmp_path, monkeypatch, capsys):
    from nimbus.tools import lut_4dstem as cli

    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    assert cli.main(CLI_ARGS + ["--camera-cache"], microscope=scope,
                    ask=lambda prompt: "scan") == 0
    out = capsys.readouterr().out
    assert "SIGHTX LIVE CACHE" in out and "5 frame(s), checked" in out
    assert "SightX live cache used with 5 discard(s) per point" in out
    assert _holds(scope)[-1]["camera_cache"] is True


def test_the_command_line_refuses_without_a_traceback(tmp_path, monkeypatch, capsys):
    from nimbus.tools import lut_4dstem as cli

    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    scope.camera_cache_refusal = "SightX does not answer"
    assert cli.main(CLI_ARGS + ["--camera-cache"], microscope=scope,
                    ask=lambda prompt: "scan") == 2
    assert "refused: the SightX camera cache cannot be used" in capsys.readouterr().out
    for bad in (["--no-mdp-hold"], ["--discard-frames", "0"]):
        assert cli.main(CLI_ARGS + ["--camera-cache"] + bad, microscope=_scope(),
                        ask=lambda prompt: "scan") == 2


def test_the_launcher_carries_the_sightx_name(tmp_path):
    from nimbus.tools.stage_server import stage

    stage(tmp_path, model="f200", ed_camera="TVCAM_B", sightx_camera="bottomCCD",
          allow_no_revision=True)
    (launcher,) = tmp_path.rglob("start-jeol-server.cmd")
    assert "--ed-camera TVCAM_B --sightx-camera bottomCCD" in launcher.read_text()
    with pytest.raises(ValueError, match="JEOL setting"):
        stage(tmp_path / "tfs", vendor="tfs", sightx_camera="x", allow_no_revision=True)


# --- the per-point camera through SightX (2026-12-22) ---------------------------------


class _SightXSnapshot(_SightX):
    refuse = 0                      # how many snapshots answer "not Active" first

    def snapshot_rawdata(self):
        self.log.append("sightx_snapshot")
        if self.refuse:
            self.refuse -= 1
            return {"status": "Select Detector is not Active!"}
        return np.full(16, 7, dtype="<u2").tobytes()


def _snapshot_control():
    """The real per-point camera sequence, on a fake SightX; detectorext stays the stub."""
    control = _cache_control()
    control.sightx = _SightXSnapshot(control.log)
    control._import_sightx = lambda: control.sightx
    stub = control._read_camera_frame             # logs "camera": the detectorext route
    real = JEOLControl._read_camera_frame.__get__(control)
    control._read_camera_frame = (
        lambda det, name, *args, **kwargs:
        real(det, name, *args, **kwargs) if det is control.sightx else stub(det, name, *args, **kwargs))
    control._camera_live = JEOLControl._camera_live.__get__(control)
    return control


def test_a_per_point_sightx_picture_starts_and_stops_sightx_at_every_point():
    control = _snapshot_control()
    reply = control.mdp_hold_begin(lease_s=60, snapshot_camera="sightx")
    assert reply["snapshot_camera"] == "sightx" and reply["sightx_camera_name"] == "bottomCCD"
    outs = [control.acquire_ed_at(x, 0.0, 0.05, samples=2) for x in (0.0, 0.1)]
    control.mdp_hold_end()
    for out in outs:
        assert out["camera_name"] == "TVCAM_B"          # the calibration key is unchanged
        assert out["beam"]["camera_route"] == "sightx_snapshot"
        assert out["beam"]["sightx_camera_name"] == "bottomCCD"
        assert out["image"].shape == (4, 4) and int(out["image"][0, 0]) == 7   # SightX's bytes
    log = control.log
    assert log.count("sightx_snapshot") == 2
    assert log.count("sightx_livestart") == 2 and log.count("sightx_livestop") == 2
    assert "camera" not in log and "cache_on" not in log    # neither detectorext nor the cache
    # the camera is started only after the beam is on the point
    first_mdp_live = log.index("livestart")
    assert first_mdp_live < log.index("sightx_livestart")


def test_without_the_option_the_per_point_picture_is_still_detectorext():
    control = _snapshot_control()
    reply = control.mdp_hold_begin(lease_s=60)
    assert reply["snapshot_camera"] == "detectorext"
    out = control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)
    control.mdp_hold_end()
    assert out["beam"]["camera_route"] == "snapshot"
    assert "sightx_snapshot" not in control.log


def test_a_per_point_sightx_picture_is_refused_before_the_session_when_sightx_is_closed():
    control = _snapshot_control()
    control.sightx.connected = False
    with pytest.raises(RuntimeError, match="SightX does not answer"):
        control.mdp_hold_begin(lease_s=60, snapshot_camera="sightx")
    assert "mdp_on" not in control.log


def test_an_unknown_per_point_camera_is_refused():
    with pytest.raises(ValueError, match="snapshot_camera"):
        _snapshot_control().mdp_hold_begin(lease_s=60, snapshot_camera="femtus")


def test_the_dispatcher_passes_the_per_point_camera():
    control = _snapshot_control()
    out = _dispatch(control, {"type": "mdp_hold_begin", "lease_s": 60,
                              "snapshot_camera": "sightx"})
    assert out["reply_data"]["snapshot_camera"] == "sightx"
    control.mdp_hold_end()


def test_a_scan_takes_its_per_point_pictures_through_sightx_by_default(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path)
    (hold,) = _holds(scope)
    assert hold["snapshot_camera"] == "sightx" and not hold["camera_live"]
    assert any(name == "check_camera_cache" for name, _ in scope.calls)
    assert any("through SightX's snapshot_rawdata" in n for n in result.notes)
    assert "SightX snapshot (bottomCCD)" in str(_acq(tmp_path)("camera_mode"))


def test_detectorext_stays_available_as_the_control(tmp_path):
    scope = _scope()
    result = _run(scope, tmp_path, snapshot_camera="detectorext")
    (hold,) = _holds(scope)
    assert "snapshot_camera" not in hold
    assert not any(name == "check_camera_cache" for name, _ in scope.calls)
    assert any("detectorext's snapshot_rawdata" in n for n in result.notes)
    assert "detectorext snapshot" in str(_acq(tmp_path)("camera_mode"))


def test_a_per_point_sightx_picture_with_sightx_closed_refuses_before_anything_moves(tmp_path):
    scope = _scope()
    scope.camera_cache_refusal = "SightX does not answer"
    with pytest.raises(CameraCacheUnavailable, match="SightX does not answer"):
        _run(scope, tmp_path)
    assert [name for name, _ in scope.calls] == ["check_camera_cache"]
    assert not list(tmp_path.rglob("*"))


def test_a_server_that_ignores_the_per_point_sightx_camera_is_refused_before_a_pattern(tmp_path):
    scope = _scope()
    scope.supports_sightx_snapshot = False
    with pytest.raises(CameraCacheUnavailable, match="Re-stage the server"):
        _run(scope, tmp_path)
    assert not any(name == "acquire_ed_at" for name, _ in scope.calls)
    assert not scope.mdp_held                      # the hold was released


def test_a_per_point_sightx_picture_needs_the_hold():
    with pytest.raises(ValueError, match="hold_mdp=False"):
        _run(_scope(), None, hold_mdp=False)


def test_a_not_active_refusal_restarts_sightx_and_takes_the_picture_again():
    # F200 2026-12-22: "Select Detector is not Active!" after 23 and 40 good points.
    control = _snapshot_control()
    control.SIGHTX_SNAPSHOT_RETRY_WAIT_S = 0.0
    control.mdp_hold_begin(lease_s=60, snapshot_camera="sightx")
    control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)
    control.sightx.refuse = 2
    out = control.acquire_ed_at(0.1, 0.0, 0.05, samples=2)
    control.mdp_hold_end()
    assert int(out["image"][0, 0]) == 7
    log = control.log
    # every attempt is started and stopped: 1 + 3 pictures, 4 starts and 4 stops
    assert log.count("sightx_snapshot") == 4
    assert log.count("sightx_livestart") == 4 and log.count("sightx_livestop") == 4


def test_a_camera_that_stays_not_active_ends_the_point_with_the_reason():
    from nimbus.servers.jeol.server import CameraNotActive

    control = _snapshot_control()
    control.SIGHTX_SNAPSHOT_RETRY_WAIT_S = 0.0
    control.mdp_hold_begin(lease_s=60, snapshot_camera="sightx")
    control.sightx.refuse = 99
    with pytest.raises(CameraNotActive, match="not Active"):
        control.acquire_ed_at(0.0, 0.0, 0.05, samples=2)
    control.mdp_hold_end()
    assert control.log.count("sightx_snapshot") == control.SIGHTX_SNAPSHOT_ATTEMPTS
    assert control.log.count("sightx_livestart") == control.log.count("sightx_livestop")

