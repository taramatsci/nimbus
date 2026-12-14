"""The lab's measured reciprocal calibrations for diffraction cameras.

FEMTUS draws a scalebar on a diffraction pattern but does not persist the
number — measured 2026-09-02, its worksheet reports ``{Scale: 216663, Unit:
Nanometer}`` in both MAG and DIFF, which is the sensor's pixels-per-metre and
real space in either mode. So the reciprocal scale is measured by the operator
and typed in, and the interesting behaviour is all about not corrupting it on
the way through.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from nimbus.metadata import ed_calibration as C


@pytest.fixture(autouse=True)
def site_file(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_ED_CALIBRATION_FILE", str(tmp_path / "ed.json"))
    C.reset_warning_state()
    yield tmp_path / "ed.json"


# --- units ---------------------------------------------------------------


def test_inverse_angstrom_is_ten_inverse_nanometres():
    """1 A = 0.1 nm, so 1/A is TEN times 1/nm.

    Getting this backwards is a factor of 100 in d-spacing and the result still
    looks like a diffraction pattern, which is why the unit is required at
    entry rather than inferred from the magnitude.
    """
    assert C.to_inv_nm(0.000614, "1/A") == pytest.approx(0.00614)
    assert C.to_inv_nm(0.00614, "1/nm") == pytest.approx(0.00614)


def test_unit_is_case_insensitive():
    """`1/A` is how anyone writes it; the store is lower-cased internally."""
    assert C.to_inv_nm(1.0, "1/A") == C.to_inv_nm(1.0, "1/a")
    assert C.to_inv_nm(1.0, "1/NM") == C.to_inv_nm(1.0, "1/nm")


def test_an_unknown_unit_is_refused_not_assumed():
    with pytest.raises(ValueError, match="not a reciprocal unit"):
        C.to_inv_nm(1.0, "nm")  # a length, not a reciprocal length


def test_a_non_positive_scale_is_refused():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="greater than zero"):
            C.to_inv_nm(bad, "1/nm")


# --- camera length -------------------------------------------------------


def test_operator_input_reads_a_bare_number_as_millimetres():
    """What somebody typing `--camera-length 300` means."""
    assert C.parse_camera_length_mm("300") == 300
    assert C.parse_camera_length_mm("300mm") == 300
    assert C.parse_camera_length_mm("30cm") == 300
    assert C.parse_camera_length_mm("0.3m") == 300
    assert C.parse_camera_length_mm("1500 mm") == 1500


def test_instrument_input_is_metres():
    """``DiffractionFrame.camera_length_m`` says metres, so this side is metres."""
    assert C.metres_to_mm(0.3) == 300
    assert C.metres_to_mm(1.5) == 1500


def test_the_two_conventions_are_separate_functions():
    """One function that guessed by argument type read ``300`` as 300 metres.

    The operator side and the instrument side disagree about what a bare number
    means, and only the combination is ambiguous — so they are not combined.
    """
    assert C.parse_camera_length_mm("300") == 300      # millimetres
    assert C.metres_to_mm(0.3) == 300                  # metres
    with pytest.raises(ValueError, match="not a lens setting"):
        C.metres_to_mm(300)                            # would be 300 m


def test_an_implausible_length_is_refused():
    with pytest.raises(ValueError, match="not a lens setting"):
        C.parse_camera_length_mm("300m")


# --- storage and lookup --------------------------------------------------


#: The CM the tests calibrate at: quasi-parallel STEM's final CM on the F200.
CM = 0x8000


def lk(*args, **kw):
    """``C.lookup`` at the tests' CM unless a test says otherwise."""
    kw.setdefault("cm", CM)
    return C.lookup(*args, **kw)


def wc(*args, **kw):
    """``C.write_calibration`` at the tests' CM unless a test says otherwise."""
    kw.setdefault("cm", CM)
    return C.write_calibration(*args, **kw)


def _store(**kw):
    kw.setdefault("cm", CM)
    kw.setdefault("binning", (1, 1))
    kw.setdefault("scale_inv_nm", 0.00614)
    kw.setdefault("entered_value", 0.000614)
    kw.setdefault("entered_unit", "1/A")
    return C.write_calibration("TVCAM_B", 300, **kw)


def test_a_calibration_round_trips(site_file):
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    scale, source = lk("TVCAM_B", 0.3, binning=(1, 1))
    assert scale == pytest.approx(0.00614)
    assert source == "calibration_file"


def test_what_the_operator_actually_typed_is_kept(site_file):
    """If the conversion here is ever wrong, the measurement must survive it."""
    _store()
    entry = json.loads(site_file.read_text())["TVCAM_B"]["300"]["1x1"]["unknown"]["0x8000"]
    assert entry["entered_value"] == pytest.approx(0.000614)
    assert entry["entered_unit"] == "1/A"
    assert entry["unit"] == "1/nm"


def test_an_uncalibrated_length_returns_none_and_warns_once():
    _store()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert lk("TVCAM_B", 1.5, binning=(1, 1)) == (None, None)
        assert lk("TVCAM_B", 1.5, binning=(1, 1)) == (None, None)
    assert len(caught) == 1, "a tilt series would warn once per pattern"
    assert "1500 mm" in str(caught[0].message)


def test_a_nearby_camera_length_is_never_borrowed():
    """Two lens settings are two settings. Borrowing one for the other puts a
    wrong reciprocal axis on a pattern with nothing to mark it."""
    _store()
    assert lk("TVCAM_B", 0.25, binning=(1, 1), warn=False) == (None, None)
    assert lk("TVCAM_B", 0.301, binning=(1, 1), warn=False) == (None, None)


def test_another_camera_does_not_match():
    """Cameras differ in pixel pitch; a name is part of the key."""
    _store()
    assert lk("DFI_U", 0.3, binning=(1, 1), warn=False) == (None, None)


def test_no_camera_or_no_length_is_simply_absent():
    _store()
    assert lk(None, 0.3, binning=(1, 1), warn=False) == (None, None)
    assert lk("TVCAM_B", None, binning=(1, 1), warn=False) == (None, None)


def test_a_damaged_file_is_refused_not_ignored(site_file):
    """Silently ignoring it would drop axes off every pattern with no sign."""
    site_file.write_text("{not json")
    with pytest.raises(ValueError, match="not readable as JSON"):
        C.read_calibrations()


def test_missing_file_is_not_an_error():
    """A lab that has never calibrated is in a legitimate state."""
    assert C.read_calibrations() == {}


# --- geometry drift ------------------------------------------------------


def test_a_changed_sensor_pitch_warns_but_still_applies():
    """Binning is keyed on, but the pitch is a second, independent check.

    The readout area can change without the binning doing so — the F200 camera
    reports a centred crop of a 5688x3336 sensor — and that also moves the
    effective pitch.
    """
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scale, source = lk("TVCAM_B", 0.3, binning=(1, 1),
                                 sensor_pitch_m=9.231e-6)
    assert scale == pytest.approx(0.00614), "refusing would be worse than warning"
    assert any("pitch" in str(w.message) for w in caught)


def test_a_changed_readout_size_warns():
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lk("TVCAM_B", 0.3, binning=(1, 1), image_shape=(1024, 1024))
    assert any("readout" in str(w.message) for w in caught)


def test_matching_geometry_is_silent():
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lk("TVCAM_B", 0.3, binning=(1, 1),
                 sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    assert not caught


# --- the CLI -------------------------------------------------------------


def test_cli_add_and_list(capsys, site_file):
    from nimbus.tools.ed_calibration import main

    assert main(["add", "--cm", "8000", "--camera", "TVCAM_B", "--camera-length", "300mm",
                 "--illumination", "STEM", "--scale", "0.000614", "--unit", "1/A"]) == 0
    out = capsys.readouterr().out
    assert "0.00614" in out
    assert "10x" in out, "a factor-of-ten conversion must be visible when made"

    assert main(["list"]) == 0
    listed = capsys.readouterr().out
    assert "TVCAM_B" in listed and "300" in listed


def test_cli_accepts_the_natural_spelling_of_inverse_angstrom(site_file):
    """`1/A` is how it is written. An argparse `choices` list of lower-cased
    keys refused it while appearing to contain it."""
    from nimbus.tools.ed_calibration import main

    assert main(["add", "--cm", "8000", "--camera", "C", "--camera-length", "300mm",
                 "--illumination", "STEM", "--scale", "1", "--unit", "1/A"]) == 0


def test_cli_refuses_a_bad_unit_helpfully(capsys, site_file):
    from nimbus.tools.ed_calibration import main

    assert main(["add", "--cm", "8000", "--camera", "C", "--camera-length", "300mm",
                 "--illumination", "STEM", "--scale", "1", "--unit", "nm"]) == 1
    assert "not a reciprocal unit" in capsys.readouterr().out


# --- through the microscope ----------------------------------------------


class _FakeJEOL:
    """Only the reply shape matters here; the transport is not under test."""

    def __init__(self, camera_length_m):
        self._len = camera_length_m
        self.optics_reads = 0

    binning_reported = (1, 1)
    #: What ``get_optics_state`` reports for CM; ``None`` fails the read.
    cm = CM

    def _call(self, name, **kw):
        if name == "get_optics_state":
            self.optics_reads += 1
            if self.cm is None:
                raise RuntimeError("GetFLCInfo failed")
            return {"lenses": {"CM": {"value": self.cm, "flc": True}}}
        if name in ("mdp_hold_begin", "mdp_hold_end"):
            return {"held": name == "mdp_hold_begin", "setup_once": False}
        return {"image": np.zeros((2048, 2048), dtype=np.uint16),
                "camera_name": "TVCAM_B", "camera_length_m": self._len,
                "sensor_pitch_m": 4.6155e-6, "high_tension_v": 200000.0,
                "exposure_s": 0.1033, "pixel_to_inv_nm": None,
                "binning": self.binning_reported,
                "calibration_source": None, "detector_settings": {}}

    def _refuse_unsettable_ed(self, spot_size):
        pass

    def has_capability(self, *a, **k):
        return False

    def require_capability(self, *a, **k):
        pass


def _bind(fake):
    from nimbus.microscopes.jeol.base import _NOT_HELD, JEOLMicroscopeBase

    fake._hold_cm = _NOT_HELD
    for name in ("get_optics_state", "_read_cm", "_cm_for_calibration", "mdp_hold_begin",
                 "mdp_hold_end"):
        setattr(fake, name, getattr(JEOLMicroscopeBase, name).__get__(fake))
    fake.acquire_ed = JEOLMicroscopeBase.acquire_ed.__get__(fake)
    fake.acquire_ed_at = JEOLMicroscopeBase.acquire_ed_at.__get__(fake)
    fake._diffraction_frame = JEOLMicroscopeBase._diffraction_frame.__get__(fake)
    fake._refuse_camera_behind_haadf = (
        JEOLMicroscopeBase._refuse_camera_behind_haadf.__get__(fake)
    )
    return fake


def _microscope(camera_length_m):
    return _bind(_FakeJEOL(camera_length_m))


def test_acquire_ed_fills_the_calibration_when_one_exists():
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    ed = _microscope(0.3).acquire_ed(exposure=0.1)
    assert ed.pixel_to_inv_nm == pytest.approx(0.00614)
    assert ed.unit == "1/nm"
    assert ed.calibration_source == "calibration_file"


def test_acquire_ed_leaves_it_absent_when_none_exists():
    """Bare index axes, exactly as an uncalibrated spectrum gets."""
    _store()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ed = _microscope(1.5).acquire_ed(exposure=0.1)
    assert ed.pixel_to_inv_nm is None
    assert ed.unit is None
    assert ed.calibration_source is None
    # The inputs still travel, so a calibration measured later applies to it.
    assert ed.camera_length_m == 1.5
    assert ed.sensor_pitch_m == pytest.approx(4.6155e-6)
    assert ed.camera_name == "TVCAM_B"



# --- binning -------------------------------------------------------------
#
# The question that prompted these: "when you read out the camera you have no
# idea of the binning? So it will fail if a person changes the binning?"
#
# It would have. Binning was set and never read, so a calibration measured at
# 1x1 would have been applied to a 2x2 pattern with a scale that is wrong by
# exactly the binning factor. get_detectorsetting() carries BinningSize and the
# server already fetched that dict for the exposure read-back.


def test_binning_is_part_of_the_key():
    """A 2x2 pattern must not get a 1x1 scale: binning multiplies the pixel
    pitch, so it multiplies the reciprocal scale."""
    wc("TVCAM_B", 300, binning=(1, 1), scale_inv_nm=0.00614,
                        entered_value=0.000614, entered_unit="1/A")
    wc("TVCAM_B", 300, binning=(2, 2), scale_inv_nm=0.01228,
                        entered_value=0.001228, entered_unit="1/A")

    assert lk("TVCAM_B", 0.3, binning=(1, 1))[0] == pytest.approx(0.00614)
    assert lk("TVCAM_B", 0.3, binning=(2, 2))[0] == pytest.approx(0.01228)


def test_an_uncalibrated_binning_does_not_borrow_another():
    wc("TVCAM_B", 300, binning=(1, 1), scale_inv_nm=0.00614,
                        entered_value=0.00614, entered_unit="1/nm")
    assert lk("TVCAM_B", 0.3, binning=(4, 4), warn=False) == (None, None)


def test_unknown_binning_is_not_treated_as_1x1():
    """A camera that does not report binning has not said it is unbinned."""
    wc("TVCAM_B", 300, binning=(1, 1), scale_inv_nm=0.00614,
                        entered_value=0.00614, entered_unit="1/nm")
    assert lk("TVCAM_B", 0.3, binning=None, warn=False) == (None, None)


def test_the_warning_names_the_binning_and_what_is_calibrated():
    """A 300 mm entry exists and the operator changed binning in the GUI. A
    message saying only "no calibration at 300 mm" would look like data loss."""
    wc("TVCAM_B", 300, binning=(1, 1), scale_inv_nm=0.00614,
                        entered_value=0.00614, entered_unit="1/nm")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lk("TVCAM_B", 0.3, binning=(4, 4))
    message = str(caught[0].message)
    assert "binning 4x4" in message
    assert "1x1" in message, "must say which binnings ARE calibrated"


def test_binning_key_spelling():
    assert C.binning_key((2, 2)) == "2x2"
    assert C.binning_key((1, 2)) == "1x2"
    assert C.binning_key(None) == "unknown"


def test_the_server_reads_binning_back_rather_than_echoing_the_request():
    """It was in get_detectorsetting() all along, beside the exposure."""
    from nimbus.servers.jeol.server import JEOLControl

    read = JEOLControl._binning_of
    assert read({"BinningSize": {"Width": 2, "Height": 2}}) == (2, 2)
    assert read({"BinningSize": {"Width": 1, "Height": 1}}) == (1, 1)
    # BinningIndex indexes a list this cannot see, so it is not a substitute.
    assert read({"BinningIndex": 0}) is None
    assert read({}) is None
    assert read(None) is None


def test_acquire_ed_uses_the_binning_the_camera_reports():
    wc("TVCAM_B", 300, binning=(2, 2), scale_inv_nm=0.01228,
                        entered_value=0.01228, entered_unit="1/nm")

    fake = _FakeJEOL(0.3)
    fake.binning_reported = (2, 2)
    ed = _bind(fake).acquire_ed(exposure=0.1)
    assert ed.binning == (2, 2)
    assert ed.pixel_to_inv_nm == pytest.approx(0.01228)


def test_acquire_ed_refuses_to_apply_across_a_binning_change():
    """The failure this was all for: calibrated at 1x1, acquired at 2x2."""
    wc("TVCAM_B", 300, binning=(1, 1), scale_inv_nm=0.00614,
                        entered_value=0.00614, entered_unit="1/nm")

    fake = _FakeJEOL(0.3)
    fake.binning_reported = (2, 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ed = _bind(fake).acquire_ed(exposure=0.1)
    assert ed.pixel_to_inv_nm is None, "a 1x1 scale must not reach a 2x2 pattern"
    assert ed.binning == (2, 2), "but the archive still records what it was"
    assert any("binning 2x2" in str(w.message) for w in caught)


# --- a pattern at an MDP LUT position ------------------------------------------


class _HeldJEOL(_FakeJEOL):
    """``acquire_ed_at`` replies like ``acquire_ed`` plus the ``beam`` block."""

    def _call(self, name, **kw):
        if name != "acquire_ed_at":
            return super()._call(name, **kw)
        self.sent = (name, kw)
        reply = super()._call(name, **kw)
        reply["beam"] = {"requested": [kw["x"], kw["y"]], "signal": 93.0,
                         "lut_position_before": [[kw["x"], kw["y"]]] * 2,
                         "lut_position_after": [[kw["x"], kw["y"]]] * 2}
        return reply


def test_acquire_ed_at_sends_the_position_and_returns_the_frame_and_the_beam():
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    scope = _bind(_HeldJEOL(0.3))
    held = scope.acquire_ed_at((0.25, -0.5), exposure=0.1, samples=4)
    name, kw = scope.sent
    assert name == "acquire_ed_at"
    assert (kw["x"], kw["y"], kw["samples"]) == (0.25, -0.5, 4)
    assert kw["dwell_us"] == pytest.approx(30.0)
    # Same frame building as acquire_ed: the calibration applies.
    assert held.frame.pixel_to_inv_nm == pytest.approx(0.00614)
    assert held.beam["requested"] == [0.25, -0.5]


def test_acquire_ed_at_refuses_behind_an_inserted_haadf():
    scope = _bind(_HeldJEOL(0.3))
    scope.declared_capabilities = {"detector_mechanics": True}
    scope.get_detector_inserted = lambda: True
    with pytest.raises(RuntimeError, match="cannot see past it"):
        scope.acquire_ed_at((0.0, 0.0), exposure=0.1)
    assert not hasattr(scope, "sent")


# --- illumination: the fourth key level (2026-11-22) ------------------------------


@pytest.mark.parametrize("imaging, probe, key", [
    ("STEM", [0, "TEM"], "STEM"),          # F200 STEM reads probe mode TEM: not used
    ("STEM", None, "STEM"),
    ("TEM", [2, "NBD"], "TEM/NBD"),
    ("TEM", [0, "TEM"], "TEM/TEM"),
    ("TEM", [3, "NBD"], "TEM/unknown"),    # index and name disagree: not trusted
    ("TEM", None, "TEM/unknown"),
    (None, [2, "NBD"], "unknown"),         # an older server sends no imaging mode
    ("", None, "unknown"),
])
def test_illumination_key(imaging, probe, key):
    assert C.illumination_key(imaging, probe) == key


def test_illumination_spellings_and_refusal():
    assert C.parse_illumination("stem") == "STEM"
    assert C.parse_illumination("tem-nbd") == "TEM/NBD"
    assert C.parse_illumination("TEM:CBD") == "TEM/CBD"
    assert C.parse_illumination("Unknown") == "unknown"
    with pytest.raises(ValueError, match="not one of"):
        C.parse_illumination("parallel")


def test_an_entry_from_before_the_key_reads_as_unknown_never_relabelled(site_file):
    """Before 2026-11-22 a file stopped at binning: illumination and CM read as unknown."""
    site_file.write_text(json.dumps({"TVCAM_B": {"300": {"1x1": {
        "scale_inv_nm": 0.00614, "unit": "1/nm", "entered_value": 0.000614,
        "entered_unit": "1/A", "binning": "1x1"}}}}))
    store = C.read_calibrations()
    assert list(store["TVCAM_B"]["300"]["1x1"]) == ["unknown"]
    assert list(store["TVCAM_B"]["300"]["1x1"]["unknown"]) == [C.UNKNOWN_CM]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Applies to nothing until migrated: at any CM, and with the CM unread.
        assert lk("TVCAM_B", 0.3, binning=(1, 1)) == (None, None)
        assert lk("TVCAM_B", 0.3, binning=(1, 1), cm=None) == (None, None)
        assert lk("TVCAM_B", 0.3, binning=(1, 1), illumination="STEM") == (None, None)


def test_an_entry_from_before_2_2_1_reads_as_cm_unknown(site_file):
    site_file.write_text(json.dumps({"TVCAM_B": {"80": {"2x2": {"STEM": {
        "scale_inv_nm": 0.06085, "unit": "1/nm", "entered_value": 0.06085,
        "entered_unit": "1/nm", "binning": "2x2", "illumination": "STEM",
        "note": "Si 111, CM 8000 only"}}}}}))
    entry = C.read_calibrations()["TVCAM_B"]["80"]["2x2"]["STEM"][C.UNKNOWN_CM]
    assert entry["cm"] == C.UNKNOWN_CM and entry["note"] == "Si 111, CM 8000 only"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert lk("TVCAM_B", 0.08, binning=(2, 2), illumination="STEM") == (None, None)
    assert "nimbus ed-calibration migrate" in str(caught[0].message)
    assert [e[:4] for e in C.entries_without_cm()] == [("TVCAM_B", "80", "2x2", "STEM")]


def test_writing_keeps_an_old_entry_under_unknown(site_file):
    site_file.write_text(json.dumps({"TVCAM_B": {"300": {"1x1": {
        "scale_inv_nm": 0.00614, "unit": "1/nm", "entered_value": 0.00614,
        "entered_unit": "1/nm"}}}}))
    wc("TVCAM_B", 300, binning=(1, 1), illumination="STEM",
       scale_inv_nm=0.0172, entered_value=0.0172, entered_unit="1/nm")
    raw = json.loads(site_file.read_text())["TVCAM_B"]["300"]["1x1"]
    assert raw["unknown"][C.UNKNOWN_CM]["scale_inv_nm"] == pytest.approx(0.00614)
    assert raw["STEM"]["0x8000"]["scale_inv_nm"] == pytest.approx(0.0172)
    assert raw["STEM"]["0x8000"]["illumination"] == "STEM"
    assert raw["STEM"]["0x8000"]["cm"] == "0x8000"


# --- CM in the key (2.2.1) -------------------------------------------------


def test_a_scale_applies_only_at_its_own_cm(site_file):
    """8.5 % at 80 mm between CM 0 and 0x8000 on the F200 (2026-12-11)."""
    wc("TVCAM_B", 80, binning=(2, 2), illumination="STEM", cm=0x8000,
       scale_inv_nm=0.0609, entered_value=0.0609, entered_unit="1/nm")
    wc("TVCAM_B", 80, binning=(2, 2), illumination="STEM", cm=0x0000,
       scale_inv_nm=0.0660, entered_value=0.0660, entered_unit="1/nm")
    assert lk("TVCAM_B", 0.08, binning=(2, 2), illumination="STEM", cm=0x8000)[0] == \
        pytest.approx(0.0609)
    assert lk("TVCAM_B", 0.08, binning=(2, 2), illumination="STEM", cm=0)[0] == \
        pytest.approx(0.0660)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert lk("TVCAM_B", 0.08, binning=(2, 2), illumination="STEM", cm=0x6000) == \
            (None, None)
    text = str(caught[0].message)
    assert "CM 0x6000" in text and "2x2 STEM CM 0x8000" in text and "--cm 6000" in text


def test_an_unread_cm_matches_nothing_and_says_why(site_file):
    wc("TVCAM_B", 80, binning=(2, 2), illumination="STEM",
       scale_inv_nm=0.0609, entered_value=0.0609, entered_unit="1/nm")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert lk("TVCAM_B", 0.08, binning=(2, 2), illumination="STEM", cm=None) == \
            (None, None)
    assert "CM could not be read" in str(caught[0].message)


@pytest.mark.parametrize("text", ["8000", "0x8000", "0X8000", "CM 8000", " 8000 ", 0x8000])
def test_cm_is_read_as_hexadecimal(text):
    assert C.parse_cm(text) == 0x8000
    assert C.cm_key(C.parse_cm(text)) == "0x8000"


@pytest.mark.parametrize("text", ["", "80g0", "1F400", "-1", "8000.0", True])
def test_a_cm_that_is_not_a_dac_value_is_refused(text):
    with pytest.raises(ValueError):
        C.parse_cm(text)


def test_writing_needs_a_cm():
    with pytest.raises(TypeError):
        C.write_calibration("TVCAM_B", 80, binning=(2, 2), illumination="STEM",
                            scale_inv_nm=0.06, entered_value=0.06, entered_unit="1/nm")


# --- the one-off migration --------------------------------------------------


def _old_file(site_file):
    site_file.write_text(json.dumps({"TVCAM_B": {
        "80": {"2x2": {"STEM": {"scale_inv_nm": 0.06085, "unit": "1/nm",
                                "entered_value": 0.06085, "entered_unit": "1/nm",
                                "note": "Si 111, CM 8000 only"}}},
        "120": {"2x2": {"STEM": {"scale_inv_nm": 0.03789, "unit": "1/nm",
                                 "entered_value": 0.03789, "entered_unit": "1/nm"}}}}}))


def test_assign_cm_moves_the_entry_and_says_it_was_assigned(site_file):
    _old_file(site_file)
    C.assign_cm("TVCAM_B", 80, "2x2", "STEM", "8000")
    entry = json.loads(site_file.read_text())["TVCAM_B"]["80"]["2x2"]["STEM"]["0x8000"]
    assert entry["cm"] == "0x8000" and "migration" in entry["cm_source"]
    assert entry["cm_assigned_utc"] and entry["note"] == "Si 111, CM 8000 only"
    assert lk("TVCAM_B", 0.08, binning=(2, 2), illumination="STEM")[0] == \
        pytest.approx(0.06085)
    # The other entry is untouched and still applies to nothing.
    assert [e[1] for e in C.entries_without_cm()] == ["120"]


def test_assign_cm_refuses_a_missing_entry_or_an_occupied_cm(site_file):
    _old_file(site_file)
    with pytest.raises(ValueError, match="no entry without a CM"):
        C.assign_cm("TVCAM_B", 300, "2x2", "STEM", "8000")
    wc("TVCAM_B", 80, binning=(2, 2), illumination="STEM",
       scale_inv_nm=0.0609, entered_value=0.0609, entered_unit="1/nm")
    with pytest.raises(ValueError, match="already has an entry at CM 0x8000"):
        C.assign_cm("TVCAM_B", 80, "2x2", "STEM", "8000")


def test_cli_migrate_asks_for_each_entry_and_backs_the_file_up(site_file, capsys):
    from nimbus.tools.ed_calibration import _cmd_migrate, main

    _old_file(site_file)
    answers = iter(["80g0", "8000", ""])          # 80 mm after one typo; 120 mm left
    args = type("A", (), {"camera": None, "camera_length": None, "binning": "1x1",
                          "illumination": None, "cm": None})()
    assert _cmd_migrate(args, ask=lambda prompt: next(answers)) == 0
    out = capsys.readouterr().out
    assert "Si 111, CM 8000 only" in out, "the note is shown: it is where the CM was written"
    assert "not a hexadecimal DAC value" in out
    assert "now CM 0x8000" in out
    backups = list(site_file.parent.glob("ed.json.before-cm-*"))
    assert len(backups) == 1 and "0x8000" not in backups[0].read_text()
    assert [e[1] for e in C.entries_without_cm()] == ["120"]

    assert main(["migrate", "--camera", "TVCAM_B", "--camera-length", "120mm",
                 "--binning", "2x2", "--illumination", "STEM", "--cm", "8000"]) == 0
    assert C.entries_without_cm() == []
    assert main(["migrate"]) == 0
    assert "Nothing to migrate" in capsys.readouterr().out


def test_cli_migrate_one_entry_needs_every_selector(site_file, capsys):
    from nimbus.tools.ed_calibration import main

    _old_file(site_file)
    assert main(["migrate", "--camera", "TVCAM_B", "--cm", "8000"]) == 1
    assert "--camera-length, --illumination" in capsys.readouterr().out


def test_cli_list_shows_the_cm_and_flags_an_entry_without_one(site_file, capsys):
    from nimbus.tools.ed_calibration import main

    _old_file(site_file)
    C.assign_cm("TVCAM_B", 80, "2x2", "STEM", "8000")
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "2 calibration(s)" in out and "CM 0x8000" in out and "CM unknown" in out
    assert "applies to nothing until `nimbus ed-calibration migrate`" in out


def test_cli_add_needs_the_cm(site_file):
    from nimbus.tools.ed_calibration import main

    with pytest.raises(SystemExit):
        main(["add", "--camera", "TVCAM_B", "--camera-length", "80mm",
              "--illumination", "STEM", "--scale", "0.0609", "--unit", "1/nm"])


# --- the client reads CM --------------------------------------------------------


def test_the_client_keys_each_pattern_on_the_cm_it_reads(site_file):
    _store(sensor_pitch_m=4.6155e-6, image_shape=(2048, 2048))
    scope = _microscope(0.3)
    ed = scope.acquire_ed(exposure=0.1)
    assert ed.cm_dac == 0x8000 and ed.pixel_to_inv_nm == pytest.approx(0.00614)
    scope.cm = 0x6000                              # the operator changed CM
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ed = scope.acquire_ed(exposure=0.1)
    assert ed.cm_dac == 0x6000 and ed.pixel_to_inv_nm is None
    assert scope.optics_reads == 2, "outside a hold, CM is read for every pattern"


def test_a_failed_cm_read_costs_the_axis_not_the_pattern(site_file):
    _store()
    scope = _microscope(0.3)
    scope.cm = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ed = scope.acquire_ed(exposure=0.1)
    assert ed.image.shape == (2048, 2048)
    assert ed.cm_dac is None and ed.pixel_to_inv_nm is None
    assert "CM could not be read" in str(caught[0].message)


def test_a_held_scan_reads_cm_once_when_the_hold_opens(site_file):
    _store()
    scope = _bind(_HeldJEOL(0.3))
    scope.mdp_hold_begin()
    for _ in range(5):
        held = scope.acquire_ed_at((0.0, 0.0), exposure=0.1)
        assert held.frame.pixel_to_inv_nm == pytest.approx(0.00614)
    assert scope.optics_reads == 1
    scope.mdp_hold_end()
    scope.acquire_ed_at((0.0, 0.0), exposure=0.1)
    assert scope.optics_reads == 2, "after the hold, each pattern reads it again"


def test_a_scale_applies_only_under_its_own_illumination(site_file):
    wc("TVCAM_B", 120, binning=(1, 1), illumination="STEM",
                        scale_inv_nm=0.0172, entered_value=0.0172, entered_unit="1/nm")
    assert lk("TVCAM_B", 0.12, binning=(1, 1), illumination="STEM")[0] == \
        pytest.approx(0.0172)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert lk("TVCAM_B", 0.12, binning=(1, 1), illumination="TEM/NBD") == \
            (None, None)
    text = str(caught[0].message)
    assert "illumination TEM/NBD" in text and "1x1 STEM" in text
    assert "--illumination TEM/NBD" in text


def test_an_unknown_illumination_says_to_restage_the_server(site_file):
    wc("TVCAM_B", 120, binning=(1, 1), illumination="STEM",
                        scale_inv_nm=0.0172, entered_value=0.0172, entered_unit="1/nm")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lk("TVCAM_B", 0.12, binning=(1, 1))
    assert "re-stage" in str(caught[0].message)


def test_the_client_keys_on_what_the_server_reports(site_file):
    wc("TVCAM_B", 300, binning=(1, 1), illumination="STEM",
                        scale_inv_nm=0.0172, entered_value=0.0172, entered_unit="1/nm")
    fake = _FakeJEOL(0.3)
    base = fake._call

    fake._call = lambda name, **kw: {**base(name, **kw), "imaging_mode": "STEM",
                                     "probe_mode_raw": [0, "TEM"]}
    ed = _bind(fake).acquire_ed(exposure=0.1)
    assert ed.illumination == "STEM" and ed.pixel_to_inv_nm == pytest.approx(0.0172)

    fake._call = lambda name, **kw: {**base(name, **kw), "imaging_mode": "TEM",
                                     "probe_mode_raw": [2, "NBD"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ed = fake.acquire_ed(exposure=0.1)
    assert ed.illumination == "TEM/NBD" and ed.pixel_to_inv_nm is None


def test_cli_add_needs_the_illumination_and_list_shows_it(capsys):
    from nimbus.tools.ed_calibration import main

    with pytest.raises(SystemExit):
        main(["add", "--cm", "8000", "--camera", "TVCAM_B", "--camera-length", "120mm",
              "--scale", "0.0172", "--unit", "1/nm"])
    assert main(["add", "--cm", "8000", "--camera", "TVCAM_B", "--camera-length", "120mm",
                 "--illumination", "stem", "--scale", "0.0172", "--unit", "1/nm"]) == 0
    capsys.readouterr()
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "1 calibration(s)" in out and "STEM" in out
