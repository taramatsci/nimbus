"""SightX's live image cache as the camera route of a held 4D-STEM scan (2026-12-16).

On the F200 ``snapshot_rawdata()`` stalled for 30 s in 8 of 1792 calls and the
cache in 0 of 6003 frames. On the column with the MDP held (2026-12-17) it
passed at 51.7 ms and was refused by the counts check at 17.2 and 103.4 ms.
"""

from __future__ import annotations

import numpy as np
import pytest

zmq = pytest.importorskip("zmq", reason="the server module imports pyzmq")

from nimbus.experiments.lut_4dstem import CameraCacheUnavailable  # noqa: E402
from nimbus.experiments.lut_4dstem.lut_4dstem import (  # noqa: E402
    SYNC_SCHEME_CACHE,
    counts_ratio,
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
    assert co["discard_frames"] == 1 and co["counts_ratio"] == pytest.approx(1.0, abs=0.2)
    # Templates by snapshot, then the check and the scan through the cache.
    assert [h["camera_cache"] for h in _holds(scope)] == [False, True, True]
    field = _acq(tmp_path)
    assert field("camera_mode").startswith("SightX live cache (bottomCCD)")
    assert field("synchronisation") == SYNC_SCHEME_CACHE


def test_without_the_option_nothing_asks_for_the_cache(tmp_path):
    scope = _scope()
    _run(scope, tmp_path, camera_live=True)
    assert not any(h["camera_cache"] for h in _holds(scope))
    assert not any(name == "check_camera_cache" for name, _ in scope.calls)


def test_sightx_closed_refuses_before_anything_moves_or_is_written(tmp_path):
    scope = _scope()
    scope.camera_cache_refusal = "SightX does not answer"
    with pytest.raises(CameraCacheUnavailable, match="SightX does not answer"):
        _run(scope, tmp_path, camera_cache=True)
    assert [name for name, _ in scope.calls] == ["check_camera_cache"]
    assert not list(tmp_path.rglob("*"))


def test_a_cache_that_lags_needs_more_skips(tmp_path):
    result = _run(_scope(lag=2), tmp_path, camera_cache=True)
    assert [t["discard_frames"] for t in result.carry_over["attempts"]] == [1, 2]
    assert result.carry_over["discard_frames"] == 2 and result.done.all()


def test_counts_on_another_scale_fall_back_to_the_snapshot_camera(tmp_path):
    scope = _scope()
    scope.camera_cache_transform = lambda image: np.asarray(image) * 2
    result = _run(scope, tmp_path, camera_cache=True)
    assert result.carry_over["verdict"] == "counts differ"
    assert result.carry_over["counts_ratio"] == pytest.approx(2.0, abs=0.3)
    assert result.done.all()
    assert _holds(scope)[-1]["camera_cache"] is False
    assert _holds(scope)[-1]["camera_live"] is False
    assert any("SightX's live cache NOT used" in n for n in result.notes)
    assert _acq(tmp_path)("camera_mode") == "started and stopped per point"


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


def test_counts_ratio_is_against_the_frames_own_point():
    a, b = np.full((4, 4), 10.0), np.full((4, 4), 1000.0)
    assert counts_ratio([a, a], [b, b], ["A", "B"], [a, b]) == pytest.approx(1.0)
    assert np.isnan(counts_ratio([a * 0, a * 0], [b, b], ["A"], [a]))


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


CLI_ARGS = ["--sample-id", "fkf-au-20261118-01", "--scan-shape", "4x4", "--exposure", "0.05",
            "--survey-shape", "200x200", "--image-size", "3", "--binning", "2"]


def test_the_command_line_runs_it_and_says_so(tmp_path, monkeypatch, capsys):
    from nimbus.tools import lut_4dstem as cli

    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    assert cli.main(CLI_ARGS + ["--camera-cache"], microscope=scope,
                    ask=lambda prompt: "scan") == 0
    out = capsys.readouterr().out
    assert "SIGHTX LIVE CACHE" in out and "1-3 frame(s)" in out
    assert "SightX live cache used with 1 discard(s) per point" in out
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
