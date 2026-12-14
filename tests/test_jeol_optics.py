"""Condenser optics on the JEOL server: lenses through FLC, alignment deflectors.

The fakes reproduce what the F200 did on 2026-11-09: every setter returns
``None``; ``GetFLCInfo`` returns ``[state, value]``; ``SetFLCAbs`` puts the lens
under free control; ``SetFLCSw(id, 0)`` returns it to its preset. Function mode
names are the ones the instrument itself reported.
"""

from __future__ import annotations

import pytest


class _FakeLens:
    PRESET = {0: 0xE000, 1: 0x6AFA, 2: 0xB6C0, 3: 0x0000, 7: 0x8017}

    def __init__(self, drop=False):
        self.flc = {i: [0, v] for i, v in self.PRESET.items()}
        self.drop = drop
        self.writes = []

    def GetFLCInfo(self, lens_id):  # noqa: N802 - vendor spelling
        if lens_id not in self.flc:
            raise RuntimeError("TEMError: [Lens] An error was returned")
        return list(self.flc[lens_id])

    def SetFLCAbs(self, lens_id, value):  # noqa: N802
        self.writes.append(("SetFLCAbs", lens_id, value))
        if not self.drop:
            self.flc[lens_id] = [1, value]

    def SetFLCSw(self, lens_id, sw):  # noqa: N802
        self.writes.append(("SetFLCSw", lens_id, sw))
        if not self.drop and sw == 0:
            self.flc[lens_id] = [0, self.PRESET[lens_id]]


class _FakeDef:
    def __init__(self, drop=False):
        self.regs = {
            "CLA1": [0x7800, 0x7EE0], "CLA2": [0x6A90, 0x854C],
            "CLs": [0x8BE0, 0x80C0], "PLA": [0x8000, 0x8000], "SpotA": [0x93B8, 0x78E9],
        }
        self.drop = drop
        self.writes = []

    def __getattr__(self, attr):
        if attr.startswith("Get") and attr[3:] in self.regs:
            return lambda: list(self.regs[attr[3:]])
        if attr.startswith("Set") and attr[3:] in self.regs:
            def setter(x, y, reg=attr[3:]):
                self.writes.append((attr, x, y))
                if not self.drop:
                    self.regs[reg] = [x, y]
            return setter
        raise AttributeError(attr)


class _FakeEOS:
    _NAMES = {0: "Alignment", 2: "MAG"}  # what the F200 reports in STEM

    def __init__(self):
        self.index = 2

    def GetTemStemMode(self):  # noqa: N802
        return 1

    def GetFunctionMode(self):  # noqa: N802
        return [self.index, self._NAMES.get(self.index, "?")]

    def SelectFunctionMode(self, index):  # noqa: N802
        self.index = int(index)

    def GetSpotSize(self):  # noqa: N802
        return 9


def _server(lens=None, def3=None, eos=None):
    from nimbus.servers.jeol.server import JEOLControl

    control = JEOLControl.__new__(JEOLControl)
    control._lens = lens or _FakeLens()
    control._def3 = def3 or _FakeDef()
    control._eos = eos or _FakeEOS()
    control.get_detector_inserted = lambda: False
    return control


# --- reading ----------------------------------------------------------------


def test_optics_state_carries_flc_state_and_raw_dac_values():
    state = _server().get_optics_state()
    assert state["lenses"]["CL3"] == {"value": 0xB6C0, "flc": False}
    assert state["deflectors"]["BA1"] == [0x7800, 0x7EE0]
    assert state["deflectors"]["SPOT_A"] == [0x93B8, 0x78E9]
    assert state["spot_size_index"] == 9
    assert state["function_mode"]["name"] == "MAG"


def test_an_unreadable_lens_is_recorded_with_its_reason_not_dropped_silently():
    state = _server().get_optics_state()
    # The fake knows only five lens ids; the rest fail like the instrument.
    assert "lens:IL1" in state["unavailable"]
    assert "IL1" not in state["lenses"]
    assert "CL1" in state["lenses"]


# --- deflectors -------------------------------------------------------------


def test_a_deflector_write_is_proven_by_read_back():
    reply = _server().set_deflector("BA1", 0x7801, 0x7EE0)
    assert reply == {"name": "BA1", "before": [0x7800, 0x7EE0], "after": [0x7801, 0x7EE0]}


def test_a_dropped_deflector_write_raises_because_the_setter_says_nothing():
    with pytest.raises(RuntimeError, match="did not take"):
        _server(def3=_FakeDef(drop=True)).set_deflector("BA2", 0x6A91, 0x854C)


@pytest.mark.parametrize("name", ["SPOT_A", "SCAN1", "STEM_IS", "OLf", "ba1"])
def test_only_identified_deflectors_are_writable(name):
    def3 = _FakeDef()
    with pytest.raises(ValueError, match="not a writable deflector"):
        _server(def3=def3).set_deflector(name, 0x8000, 0x8000)
    assert def3.writes == []


@pytest.mark.parametrize("value", [-1, 0x10000, 1.5, True])
def test_values_outside_the_dac_range_are_refused_before_writing(value):
    def3 = _FakeDef()
    with pytest.raises(ValueError):
        _server(def3=def3).set_deflector("PLA", value, 0x8000)
    assert def3.writes == []


# --- lenses -----------------------------------------------------------------


def test_setting_a_lens_puts_it_under_free_control():
    reply = _server().set_lens_flc("CM", 0x0010)
    assert reply["before"] == {"value": 0x0000, "flc": False}
    assert reply["after"] == {"value": 0x0010, "flc": True}


def test_releasing_a_lens_returns_it_to_its_preset():
    server = _server()
    server.set_lens_flc("CL3", 0xB6F0)
    reply = server.release_lens_flc("CL3")
    assert reply["after"] == {"value": 0xB6C0, "flc": False}


def test_a_dropped_lens_write_raises():
    with pytest.raises(RuntimeError, match="did not take"):
        _server(lens=_FakeLens(drop=True)).set_lens_flc("CM", 0x0010)


def test_olf_is_writable_through_flc_for_the_focus_rock():
    lens = _FakeLens()
    reply = _server(lens=lens).set_lens_flc("OLf", 0x8017 + 0x100)
    assert reply["after"] == {"value": 0x8117, "flc": True}
    assert lens.writes == [("SetFLCAbs", 7, 0x8117)]


@pytest.mark.parametrize("name", ["OLc", "IL1", "PL1", "cl3"])
def test_only_condenser_lenses_and_olf_are_writable(name):
    lens = _FakeLens()
    with pytest.raises(ValueError, match="not a lens this server writes"):
        _server(lens=lens).set_lens_flc(name, 0x8000)
    assert lens.writes == []


# --- function mode names the F200 actually reports ---------------------------


def test_alignment_is_accepted_by_the_name_the_instrument_reports():
    eos = _FakeEOS()
    reply = _server(eos=eos).select_function_mode("Alignment")
    assert eos.index == 0
    assert reply["name"] == "Alignment"


def test_mag_in_stem_resolves_to_index_two():
    eos = _FakeEOS()
    eos.index = 0
    _server(eos=eos).select_function_mode("MAG")
    assert eos.index == 2


def test_no_name_mismatch_warning_for_a_known_alias(capsys):
    eos = _FakeEOS()
    _server(eos=eos).select_function_mode("Align")
    assert "[WARN]" not in capsys.readouterr().out


def test_optics_reads_are_read_only_on_the_wire():
    from nimbus.servers.jeol.server import _READ_ONLY

    assert "get_optics_state" in _READ_ONLY
    for write in ("set_deflector", "set_lens_flc", "release_lens_flc"):
        assert write not in _READ_ONLY


# --- the screen camera ("Flu Cam"), name filled in later ----------------------


def _beam_control(beam_camera=None, package="detectorext"):
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from test_jeol_ed import _FakeCamera, _FakeDetectorExt, _settings

    raw = np.arange(64 * 32, dtype="<u2").tobytes()
    camera = _FakeCamera(raw=raw, settings=_settings(width=64, height=32))
    control = _server()
    control._detectorext_mod = _FakeDetectorExt(camera)
    control.ed_camera_name = None
    control.beam_camera_name = beam_camera
    control.beam_camera_package = package

    class _Det3:
        def GetScreen(self):  # noqa: N802
            return 0

    control._det3 = _Det3()
    return control, camera


def test_without_a_declared_screen_camera_the_server_refuses_and_says_how_to_fix_it():
    control, camera = _beam_control(beam_camera=None)
    with pytest.raises(RuntimeError, match="--beam-camera"):
        control.acquire_beam_image(0.01)
    assert camera.events == []  # nothing was started


def test_a_declared_screen_camera_returns_a_frame_with_the_read_back_exposure():
    control, camera = _beam_control(beam_camera="FLU_CAM_TBD")
    reply = control.acquire_beam_image(0.1)
    assert reply["image"].shape == (32, 64)
    assert reply["camera_name"] == "FLU_CAM_TBD"
    # The setter answered with an index (6); the archived value is the read-back.
    assert reply["exposure_s"] != 6 / 1e6
    assert reply["screen_position"] == 0
    assert reply["function_mode"]["name"] == "MAG"
    assert camera.events == ["livestart", "snapshot", "livestop"]
    assert control._detectorext_mod.opened == ["FLU_CAM_TBD"]


def test_the_screen_camera_is_stopped_even_when_the_snapshot_fails():
    control, camera = _beam_control(beam_camera="FLU_CAM_TBD")
    camera.snapshot_raises = True
    with pytest.raises(RuntimeError):
        control.acquire_beam_image(0.1)
    assert camera.events[-1] == "livestop"


class _RefusingCamera:
    """Answers the first ``refusals`` snapshots with the in-band status."""

    def __init__(self, camera, refusals):
        self._camera = camera
        self._left = refusals

    def __getattr__(self, name):
        return getattr(self._camera, name)

    def livestart(self):
        self._camera.events.append("livestart")
        return {"status": "OK"}

    def snapshot_rawdata(self):
        self._camera.events.append("snapshot")
        if self._left > 0:
            self._left -= 1
            return {"status": "Select Detector is not Active!"}
        return self._camera.raw


def _refusing(refusals):
    control, camera = _beam_control(beam_camera="FLU_CAM_TBD")
    refusing = _RefusingCamera(camera, refusals)
    control._detectorext_mod.Detector = lambda name: refusing
    control.BEAM_CAMERA_RETRY_WAIT_S = 0.0
    return control, camera


def test_a_screen_camera_refusal_is_retried_once_and_reported(capsys):
    """F200 2026-12-04: one "not Active" lost a whole alignment."""
    control, camera = _refusing(1)
    control.acquire_beam_image(0.001)            # frame 1: refused, then taken
    out = capsys.readouterr().out
    assert "refused frame 1 (attempt 1 of 2" in out
    assert "livestart() answered {'status': 'OK'}" in out
    assert "frame 1 taken on attempt 2" in out
    # Stopped before the retry started: never two livestarts in a row.
    assert camera.events == ["livestart", "snapshot", "livestop"] * 2


def test_the_reply_records_each_refusal_before_the_frame():
    control, _ = _refusing(1)
    reply = control.acquire_beam_image(0.001)
    assert reply["image"].shape == (32, 64)
    [refusal] = reply["camera_refusals"]
    assert refusal["frame"] == 1 and refusal["attempt"] == 1
    assert refusal["good_frames_before"] == 0
    assert [c[0] for c in refusal["calls_s"]][0] == "camera.livestart"


def test_a_good_frame_reports_no_refusals():
    control, _ = _beam_control(beam_camera="FLU_CAM_TBD")
    assert control.acquire_beam_image(0.001)["camera_refusals"] == []


def test_a_second_refusal_raises_the_camera_error(capsys):
    from nimbus.servers.jeol.server import CameraNotActive

    control, camera = _refusing(2)
    with pytest.raises(CameraNotActive, match="status instead of image data"):
        control.acquire_beam_image(0.001)
    assert "attempt 2 of 2" in capsys.readouterr().out
    assert camera.events[-1] == "livestop"


def test_refusals_are_counted_against_the_good_frames_before_them(capsys):
    control, _ = _refusing(0)
    for _ in range(3):
        control.acquire_beam_image(0.001)
    control._detectorext_mod.Detector(None)._left = 1
    control.acquire_beam_image(0.001)
    out = capsys.readouterr().out
    assert "refused frame 4 (attempt 1 of 2; 3 good frames since the server started" in out


def test_any_other_camera_failure_is_not_retried():
    control, camera = _beam_control(beam_camera="FLU_CAM_TBD")
    camera.snapshot_raises = True
    with pytest.raises(RuntimeError, match="fell over"):
        control.acquire_beam_image(0.1)
    assert camera.events.count("snapshot") == 1


def test_an_unknown_camera_package_is_refused_at_startup():
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(ValueError, match="detector, detectorext or sightx"):
        JEOLControl.__init__(
            JEOLControl.__new__(JEOLControl), "f200", offline=True,
            beam_camera="X", beam_camera_package="femtus",
        )


def test_the_capability_is_false_with_a_reason_until_the_camera_is_named():
    control, _ = _beam_control(beam_camera=None)
    for name in ("_probe_eds", "_probe_eds_inserted", "_probe_detector_mechanics", "_probe_ed_camera"):
        setattr(control, name, lambda: True)
    control._detectorext_mod.check_connection = lambda: True
    caps = control.capabilities()
    assert caps["present"]["beam_camera"] is False
    assert "Flu Cam" in caps["undetermined"]["beam_camera"]

    named, _ = _beam_control(beam_camera="FLU_CAM_TBD")
    for name in ("_probe_eds", "_probe_eds_inserted", "_probe_detector_mechanics", "_probe_ed_camera"):
        setattr(named, name, lambda: True)
    named._detectorext_mod.check_connection = lambda: True
    assert named.capabilities()["present"]["beam_camera"] is True


def test_the_camera_observer_refuses_an_unconfigured_server_before_any_frame():
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.microscopes.capabilities import CapabilityUnavailableError
    from nimbus.alignments.nanobeam.observers import CameraObserver

    scope = MockMicroscope()
    scope.select_function_mode("Alignment")
    scope.declared_capabilities = {"beam_camera": False}
    camera = CameraObserver(scope)
    with pytest.raises(CapabilityUnavailableError, match="beam_camera"):
        camera.observe("probe")
    assert not any(c[0] == "acquire_beam_image" for c in scope.calls)


def test_the_detector_package_opens_the_screen_camera_by_name():
    """PyJEM.detector listed 'Screen Camera' in every August session."""
    control, camera = _beam_control(beam_camera="Screen Camera", package="detector")
    opened = []

    class _DetectorModule:
        def Detector(self, name):  # noqa: N802
            opened.append(name)
            return camera

    control._detector_mod = _DetectorModule()
    reply = control.acquire_beam_image(0.05)
    assert opened == ["Screen Camera"]
    assert reply["camera_name"] == "Screen Camera"
    assert control._detectorext_mod.opened == []


def test_a_screen_that_moves_while_the_camera_runs_is_reported(capsys):
    """TEM Center lowers the screen when the Large Screen Camera is chosen."""
    control, camera = _beam_control(beam_camera="Screen Camera", package="detectorext")
    positions = iter([2, 0])

    class _Det3:
        def GetScreen(self):  # noqa: N802
            return next(positions)

    control._det3 = _Det3()
    reply = control.acquire_beam_image(0.05)
    assert reply["screen_position_before"] == 2
    assert reply["screen_position"] == 0
    assert "the screen moved" in capsys.readouterr().out
