"""Electron diffraction on JEOL: the camera, the exposure, the honest null.

Every fact pinned here was measured on the F200 on 2026-08-31, and each one is
a failure that archives *exactly like a success*:

* the camera is on the SightX detector surface, not FEMTUS — which answered
  ``['EDS', 'Image']`` and refused ``'Image'`` with "No STEM detectors
  assigned";
* ``livestart()`` is the activation gate, and without it ``snapshot_rawdata()``
  returns a status dict rather than raising;
* the exposure setter's reply reports an *index* under a key named
  ``ExposureTimeValue``, while the getter's key of the same name is
  microseconds — believing the reply archives 12 us for a 206,656 us exposure;
* exposure is quantised to ~17.221 ms rungs, so the requested value is not a
  record of the experiment;
* the frame is unsigned 16-bit, and a dark frame cannot prove that — only a
  saturating beam can, by wrapping negative under ``<i2``.

None of these raises on the instrument. That is why they are tested here.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.capabilities import Diffractor
from nimbus.microscopes.jeol import F200Microscope
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import DiffractionFrame

zmq = pytest.importorskip("zmq", reason="the server module imports pyzmq")

from nimbus.servers.jeol.server import JEOLControl  # noqa: E402

#: What ``detectorext.get_attached_detector()` actually answers on the F200.
#:
#: **No camera in it, and there never will be.** PyJEM documents the call as
#: returning "the list of available *ADF1* detectors in TEMCenter" — scan
#: detectors — while the Detector Service GUI lists the camera kinds TVCAM_B
#: and DFI_U. That mismatch is the whole reason the selection tests below
#: assert the opposite of what they did a day ago.
ATTACHED = ["ADF1", "EXT1", "EXT2"]

#: The camera kind on this instrument, per the Detector Service GUI.
#: Per-installation, not per model.
CAMERA = "TVCAM_B"


def _settings(exposure_us=103327.87586206899, index=6, width=2048, height=2048):
    """``get_detectorsetting()`` as the F200 camera actually answers it."""
    return {
        "CanBinning": True,
        "CanGain": False,
        "CanOffset": False,
        "ExposureTimeIndex": index,
        "ExposureTimeValue": exposure_us,
        # TVCAM_B: value in us, string in ms rounded to 3 decimals.
        "ExposureTimeString": "%.3f msec" % (exposure_us / 1000.0),
        "GainIndexMaximum": 0,
        "OutputImageInformation": {
            "DataBits": 16,
            "ImageSize": {"Width": width, "Height": height},
            "PixelsPerMeter": {"Horizontal": 216663.0, "Vertical": 216663.0},
        },
        "ImagingArea": {"X": 1820, "Y": 644, "Width": width, "Height": height},
    }


class _FakeCamera:
    def __init__(self, raw=None, settings=None, snapshot_raises=False):
        self.raw = raw
        self.settings = settings if settings is not None else _settings()
        self.snapshot_raises = snapshot_raises
        self.events: list[str] = []
        self.exposure_sent: float | None = None
        self.binning_sent: int | None = None

    def livestart(self):
        self.events.append("livestart")
        return {"status": "OK"}

    def livestop(self):
        self.events.append("livestop")
        return {"status": "OK"}

    def set_exposuretime_value(self, value):
        self.exposure_sent = value
        # The real reply, and the trap: this integer is the INDEX, under a key
        # named ExposureTimeValue.
        return {"ExposureTimeValue": 6}

    def set_binningindex(self, value):
        self.binning_sent = value
        return {"status": "OK"}

    def set_imaging_area(self, Width=None, Height=None):
        return {"status": "OK"}

    def get_detectorsetting(self):
        return self.settings

    def snapshot_rawdata(self):
        self.events.append("snapshot")
        if self.snapshot_raises:
            raise RuntimeError("camera fell over mid-acquisition")
        return self.raw


class _FakeDetectorExt:
    """Stands in for ``PyJEM.detectorext``.

    ``Detector(name)`` returns the camera **whatever name is asked for**, and
    that is faithful: on the instrument ``Detector('TVCAM_B')`` opens even
    though ``get_attached_detector()`` has never heard of it. Opening is not a
    test, which is why nothing here pretends it is.
    """

    def __init__(self, camera, names=None):
        self.camera = camera
        self.names = ATTACHED if names is None else names
        self.opened: list[str] = []

    def get_attached_detector(self):
        return list(self.names)

    def Detector(self, name):  # noqa: N802 - vendor's capitalisation
        self.opened.append(name)
        return self.camera


def _control(
    camera,
    names=None,
    mode=("DIFF", 4),
    mag=(1500, "mm", "1500 mm"),
    ed_camera=CAMERA,
    imaging=0,
):
    control = JEOLControl.__new__(JEOLControl)
    ext = _FakeDetectorExt(camera, names)
    control._detectorext_mod = ext
    control.ed_camera_name = ed_camera

    class _EOS:
        def GetTemStemMode(self):  # noqa: N802
            return imaging

        def GetFunctionMode(self):  # noqa: N802
            return [mode[1], mode[0]]

        def GetMagValue(self):  # noqa: N802
            return list(mag)

        def GetStemCamValue(self):  # noqa: N802
            return [200, "mm", "200 mm"]

    class _HT:
        def GetHtValue(self):  # noqa: N802
            return 200000.0

    control._eos = _EOS()
    control._ht = _HT()
    return control


# --- decoding -------------------------------------------------------------


def test_the_frame_decodes_as_unsigned_16_bit():
    """``<u2``, not ``<i2``.

    ``_decode_frame`` — the HAADF one — shapes from the STEM imaging area,
    which is wrong for a camera, and a dark frame cannot tell
    the dtypes apart: the beam-off measurement maxed at 598. Only a value
    above 32767 distinguishes them, which is why one is put here.
    """
    values = np.array([0, 40, 598, 40000, 65535, 12], dtype="<u2")
    raw = values.tobytes()

    out = JEOLControl._decode_camera_frame(raw, 3, 2)

    assert out.dtype == np.dtype("<u2")
    assert out.shape == (2, 3)
    assert out.max() == 65535, "a saturating pixel wrapped negative — int16"
    assert (out >= 0).all()


def test_a_status_dict_is_refused_before_numpy_sees_it():
    """The in-band failure: no exception, just a dict where bytes should be.

    Reaching numpy it raises a TypeError naming nothing relevant. The message
    has to name livestart, because that is the cause.
    """
    with pytest.raises(RuntimeError, match="status instead of image data"):
        JEOLControl._decode_camera_frame(
            {"status": "Select Detector is not Active!"}, 2048, 2048
        )


def test_a_byte_count_that_does_not_match_the_reported_geometry_is_refused():
    """Reshaping anyway would archive a frame with invented geometry."""
    raw = np.zeros(100, dtype="<u2").tobytes()
    with pytest.raises(RuntimeError, match="Refusing to reshape"):
        JEOLControl._decode_camera_frame(raw, 2048, 2048)


def test_a_real_sized_frame_round_trips():
    """8,388,608 bytes -> 2048x2048, the measured acquisition."""
    image = np.arange(2048 * 2048, dtype="<u2").reshape(2048, 2048)
    out = JEOLControl._decode_camera_frame(image.tobytes(), 2048, 2048)
    assert out.shape == (2048, 2048)
    assert np.array_equal(out, image)


# --- the live gate --------------------------------------------------------


def test_livestop_runs_when_the_acquisition_raises():
    """A camera left live is left exposed, and held against the next user.

    ``livestart()`` also starts the camera in FEMTUS, so this is not private
    tidiness — it is shared instrument state.
    """
    camera = _FakeCamera(raw=b"", snapshot_raises=True)
    control = _control(camera)

    with pytest.raises(RuntimeError, match="fell over"):
        control.acquire_ed(0.1)

    assert camera.events[0] == "livestart"
    assert camera.events[-1] == "livestop"


def test_livestart_precedes_the_snapshot():
    image = np.zeros((2048, 2048), dtype="<u2")
    camera = _FakeCamera(raw=image.tobytes())
    control = _control(camera)

    control.acquire_ed(0.1)

    assert camera.events == ["livestart", "snapshot", "livestop"]


# --- camera selection -----------------------------------------------------


def test_the_declared_camera_is_opened_though_it_is_not_in_the_attached_list():
    """The correction, and the single most important test in this file.

    ``get_attached_detector()`` returns ADF1 scan detectors — PyJEM says so —
    so TVCAM_B is not in it and never will be. An earlier version checked the
    name against that list and refused when it was missing, which would have
    rejected every camera on every JEOL while confidently naming SightX as the
    cause. Opening must not depend on the enumeration.
    """
    camera = _FakeCamera(raw=np.zeros((2048, 2048), dtype="<u2").tobytes())
    control = _control(camera)

    assert CAMERA not in control._detectorext_mod.get_attached_detector()

    _det, name = control._ed_camera()
    assert name == CAMERA
    assert control._detectorext_mod.opened == [CAMERA]


def test_an_explicit_name_overrides_the_declared_one():
    camera = _FakeCamera()
    control = _control(camera)
    _det, name = control._ed_camera("DFI_U")
    assert name == "DFI_U"


def test_an_undeclared_camera_falls_back_to_a_candidate_and_says_so(capsys):
    """No ``--ed-camera``. The guess is allowed, but it must be audible: the
    name is per-installation, so a silent default is one that is wrong on the
    next microscope with nothing to show for it."""
    camera = _FakeCamera()
    control = _control(camera, ed_camera=None)

    _det, name = control._ed_camera()

    assert name == "TVCAM_B"
    assert "no --ed-camera declared" in capsys.readouterr().out


def test_the_probe_answers_none_rather_than_false_when_the_camera_will_not_talk():
    """"Wrong name", "camera off" and "service down" are indistinguishable from
    here. ``capabilities`` records a raise as None with the reason, and an
    operator can act on "unknown" in a way they cannot act on a wrong False."""

    class _Silent(_FakeCamera):
        def get_detectorsetting(self):
            raise RuntimeError("Detector service did not answer")

    control = _control(_Silent())
    with pytest.raises(RuntimeError, match="did not answer"):
        control._probe_ed_camera()


def test_a_scan_detector_is_not_reported_as_a_camera():
    """ADF1 answers get_detectorsetting() perfectly happily. Reporting it as a
    diffraction camera is the plausible wrong answer that reaches an archive."""

    class _ScanDetector(_FakeCamera):
        def get_detectorsetting(self):
            return {"ImagingArea": {"Width": 512, "Height": 512}}

    control = _control(_ScanDetector())
    with pytest.raises(RuntimeError, match="not a camera"):
        control._probe_ed_camera()


def test_the_probe_accepts_a_camera_shaped_reply():
    assert _control(_FakeCamera())._probe_ed_camera() is True


def test_tem_camera_acquisition_requires_a_tem_real_space_mode():
    camera = _FakeCamera(raw=np.zeros((2048, 2048), dtype="<u2").tobytes())
    with pytest.raises(RuntimeError, match="TEM real-space function mode"):
        _control(camera, mode=("DIFF", 4)).acquire_tem_image(0.1)
    with pytest.raises(RuntimeError, match="TEM real-space function mode"):
        _control(camera, mode=("SM-MAG", 2), imaging=1).acquire_tem_image(0.1)
    assert camera.events == []


def test_tem_camera_acquisition_reuses_the_camera_but_returns_real_space_data():
    camera = _FakeCamera(raw=np.zeros((2048, 2048), dtype="<u2").tobytes())
    data = _control(camera, mode=("MAG", 0)).acquire_tem_image(0.1)

    assert data["image"].shape == (2048, 2048)
    assert data["sensor_pitch_m"] == pytest.approx(1 / 216663.0)
    assert data["camera_name"] == CAMERA
    assert "camera_length_m" not in data
    assert camera.events == ["livestart", "snapshot", "livestop"]


def test_tem_camera_acquisition_is_registered_as_a_server_route():
    from nimbus.servers.jeol.server import _dispatch

    camera = _FakeCamera(raw=np.zeros((2048, 2048), dtype="<u2").tobytes())
    reply = _dispatch(
        _control(camera, mode=("MAG", 0)),
        {"type": "acquire_tem_image", "exposure_s": 0.1},
    )

    assert reply["reply_message"] == "ok"
    assert reply["reply_data"]["image"].shape == (2048, 2048)
    assert "camera_length_m" not in reply["reply_data"]


def test_the_server_declares_the_camera_name_so_the_client_holds_none():
    """The name is per-installation. A constant in the client would be right on
    one microscope and quietly wrong on the next, which is the same mistake as
    the hard-coded ``["EDS"]`` FEMTUS detector list."""
    control = _control(_FakeCamera())

    class _Gun:
        def GetGunTypeEx(self):  # noqa: N802
            return 12

    control.model = "f200"
    control.offline = False
    control._gun = _Gun()
    control.capabilities = lambda: {"present": {}, "undetermined": {}}

    assert control.identify()["ed_camera_name"] == CAMERA


def test_acquiring_never_opens_an_mdp_session():
    """detectorext is the MDP module, but the camera runs without
    set_mdp_enable(1). Taking the scan from TEM Center for a camera acquisition
    would strand the raster for no reason."""
    image = np.zeros((2048, 2048), dtype="<u2")
    ext_calls = []

    control = _control(_FakeCamera(raw=image.tobytes()))
    control._detectorext_mod.set_mdp_enable = lambda v: ext_calls.append(v)

    control.acquire_ed(0.1)

    assert ext_calls == [], "acquire_ed touched the MDP"


# --- exposure -------------------------------------------------------------


def test_the_readback_exposure_is_archived_not_the_request():
    """The sharpest trap on this camera.

    ``set_exposuretime_value(200000.0)`` replies ``{'ExposureTimeValue': 12}``
    where 12 is the *index*; the getter's key of the same name is microseconds.
    Believing the reply archives 12 us for a 206,656 us exposure — a 17,000x
    error in a field that is present, correctly typed and plausible.
    """
    image = np.zeros((2048, 2048), dtype="<u2")
    camera = _FakeCamera(
        raw=image.tobytes(),
        settings=_settings(exposure_us=206655.75172413798, index=12),
    )
    control = _control(camera)

    out = control.acquire_ed(0.2)

    assert camera.exposure_sent == pytest.approx(200000.0), "sent microseconds"
    assert out["exposure_s"] == pytest.approx(0.20665575172413797)
    assert out["exposure_s"] != pytest.approx(0.2), "archived the request"
    assert out["exposure_s"] != pytest.approx(12e-6), "archived the index"


def test_a_missing_readback_is_refused_rather_than_falling_back():
    """Without it the archive could only claim the request, which this camera
    does not honour."""
    settings = _settings()
    del settings["ExposureTimeValue"]
    del settings["ExposureTimeString"]
    camera = _FakeCamera(raw=b"", settings=settings)

    with pytest.raises(RuntimeError, match="ExposureTimeValue absent"):
        _control(camera).acquire_ed(0.1)


# --- the exposure unit differs per camera (F200, 2026-11-16) ----------------


def test_tvcam_b_exposure_value_is_microseconds_and_keeps_its_precision():
    settings = {"ExposureTimeValue": 103327.87586206899, "ExposureTimeString": "103.328 msec"}
    assert JEOLControl._exposure_readback_us(settings) == pytest.approx(103327.87586206899)


def test_the_screen_camera_exposure_value_is_milliseconds():
    """Archived as 10 us for a 10 ms frame until the unit came from the string."""
    for value, text, us in ((10, "10 msec", 10_000.0), (20.0, "20 msec", 20_000.0)):
        settings = {"ExposureTimeValue": value, "ExposureTimeString": text}
        assert JEOLControl._exposure_readback_us(settings) == pytest.approx(us)


def test_a_value_that_matches_its_string_in_no_unit_archives_the_string(capsys):
    settings = {"ExposureTimeValue": 7.0, "ExposureTimeString": "20 msec"}
    assert JEOLControl._exposure_readback_us(settings) == pytest.approx(20_000.0)
    assert "neither in us nor in ms" in capsys.readouterr().out


def test_without_a_parseable_string_the_value_is_microseconds_and_says_so(capsys):
    settings = {"ExposureTimeValue": 5000.0, "ExposureTimeString": ""}
    assert JEOLControl._exposure_readback_us(settings) == pytest.approx(5000.0)
    assert "NOT for the Screen Camera" in capsys.readouterr().out


def test_a_camera_reporting_no_geometry_is_refused():
    """Neither of the camera's own geometry fields: nothing to shape from.
    The STEM imaging area describes a different detector and is never used."""
    settings = _settings()
    del settings["OutputImageInformation"]["ImageSize"]
    del settings["ImagingArea"]
    camera = _FakeCamera(raw=b"", settings=settings)

    with pytest.raises(RuntimeError, match="neither OutputImageInformation.ImageSize nor ImagingArea"):
        _control(camera).acquire_ed(0.1)


def test_a_missing_image_size_with_a_mismatched_frame_is_refused():
    """ImagingArea is a fallback only on an exact byte match."""
    settings = _settings()
    del settings["OutputImageInformation"]["ImageSize"]
    camera = _FakeCamera(raw=b"", settings=settings)

    with pytest.raises(RuntimeError, match="Refusing to reshape"):
        _control(camera).acquire_ed(0.1)


# --- calibration inputs ---------------------------------------------------


def test_the_reciprocal_axis_is_absent_and_the_inputs_are_recorded():
    """The honest null.

    Deriving 1/nm from a *nominal* camera length would put a plausible, wrong
    reciprocal axis on every pattern, and nothing downstream could detect it.
    The inputs are archived instead, so a calibration measured later applies
    to patterns taken today.
    """
    image = np.zeros((2048, 2048), dtype="<u2")
    control = _control(_FakeCamera(raw=image.tobytes()))

    out = control.acquire_ed(0.1)

    assert out["pixel_to_inv_nm"] is None
    assert out["calibration_source"] is None
    # 1 / 216663 -> the measured sensor pitch
    assert out["sensor_pitch_m"] == pytest.approx(4.6155e-6, rel=1e-3)
    assert out["camera_length_m"] == pytest.approx(1.5)
    assert out["high_tension_v"] == pytest.approx(200000.0)


def test_camera_length_comes_from_getmagvalue_in_diff_mode():
    """Measured: mode [4, 'DIFF'] with GetMagValue [1500, 'mm', '1500 mm'].
    In DIFF that call returns a camera length, not a magnification."""
    control = _control(_FakeCamera(), mode=("DIFF", 4), mag=(1500, "mm", "1500 mm"))
    assert control._nominal_camera_length_m() == pytest.approx(1.5)


def test_a_magnification_is_never_archived_as_a_camera_length():
    """The unit guard.

    Measured in TEM MAG: ``GetMagValue`` -> ``[600000, '', 'x600k']`` — no
    length unit. If the mode were ever misread, the number would still be a
    magnification, and 600 km is not a camera length. Absent beats that.
    """
    control = _control(_FakeCamera(), mode=("DIFF", 4), mag=(600000, "", "x600k"))
    assert control._nominal_camera_length_m() is None


# --- client side ----------------------------------------------------------


def _f200_with_ed(**extra):
    handlers = {
        "identify": lambda msg: {"model": "f200", "gun_type": 12, "offline": False},
    }
    handlers.update(extra)
    return F200Microscope(InProcessTransport(handlers))


def test_the_client_satisfies_diffractor():
    assert isinstance(_f200_with_ed(), Diffractor)


def test_the_client_returns_a_frame_with_an_absent_calibration():
    image = np.zeros((8, 8), dtype="<u2")
    mic = _f200_with_ed(
        acquire_ed=lambda msg: {
            "image": image,
            "exposure_s": 0.10332787586206899,
            "sensor_pitch_m": 4.6155e-6,
            "camera_length_m": 1.5,
            "high_tension_v": 200000.0,
            "pixel_to_inv_nm": None,
            "calibration_source": None,
            "camera_name": CAMERA,
        }
    )

    frame = mic.acquire_ed(0.1)

    assert isinstance(frame, DiffractionFrame)
    assert frame.pixel_to_inv_nm is None
    assert frame.unit is None, "no unit where there is no scale"
    assert frame.exposure_s == pytest.approx(0.10332787586206899)
    assert frame.camera_length_m == pytest.approx(1.5)
    # The server resolves the name; dropping it here would leave the archive
    # unable to say which camera took the pattern.
    assert frame.camera_name == CAMERA


def test_the_client_returns_a_real_space_camera_frame():
    image = np.zeros((8, 8), dtype="<u2")
    mic = _f200_with_ed(
        acquire_tem_image=lambda msg: {
            "image": image,
            "exposure_s": 0.10332787586206899,
            "sensor_pitch_m": 4.6155e-6,
            "binning": (2, 2),
            "camera_name": CAMERA,
        }
    )

    frame = mic.acquire_tem_image(0.1, binning=2)

    from nimbus.microscopes.types import TEMCameraFrame

    assert isinstance(frame, TEMCameraFrame)
    assert frame.image is image
    assert frame.sensor_pixel_size_m == pytest.approx(4.6155e-6)
    assert frame.binning == (2, 2)
    assert frame.exposure_s == pytest.approx(0.10332787586206899)
    assert frame.camera_name == CAMERA


def test_a_spot_size_the_server_cannot_set_is_refused():
    """Accepted-and-dropped means the archive claims a spot size the
    acquisition did not use. Same rule as EDS."""
    mic = _f200_with_ed()
    with pytest.raises(ValueError, match="spot_size"):
        mic.acquire_ed(0.1, spot_size=9)


def test_the_configured_spot_size_is_accepted():
    image = np.zeros((4, 4), dtype="<u2")
    mic = _f200_with_ed(
        acquire_ed=lambda msg: {"image": image, "exposure_s": 0.1},
    )
    frame = mic.acquire_ed(0.1, spot_size=mic.DEFAULT_ED_SPOT_SIZE)
    assert frame.image.shape == (4, 4)


def test_an_inserted_haadf_refuses_rather_than_retracting():
    """The camera cannot see past it, and this call does not move hardware —
    a physical motion buried inside an acquire stops being visible."""
    mic = _f200_with_ed(
        identify=lambda msg: {
            "model": "f200",
            "gun_type": 12,
            "offline": False,
            "capabilities": {"present": {"detector_mechanics": True}},
        },
        get_detector_inserted=lambda msg: True,
        acquire_ed=lambda msg: {"image": np.zeros((4, 4)), "exposure_s": 0.1},
    )

    with pytest.raises(RuntimeError, match="HAADF is inserted"):
        mic.acquire_ed(0.1)


# --- which field is the read-out -------------------------------------------


def _screen_camera_settings(**binning):
    """The Screen Camera as it reported itself on the F200, 2026-11-16."""
    settings = {
        "OutputImageInformation": {"ImageSize": {"Width": 1072, "Height": 1072}},
        "ImagingArea": {"X": 280, "Y": 280, "Width": 512, "Height": 512},
        "BinningSize": {"Width": 1, "Height": 1},
    }
    if binning:
        settings["BinningSize"] = binning
    return settings


def test_the_screen_camera_frame_is_shaped_from_its_imaging_area():
    """ImageSize read the 1072 sensor; the frame was 512x512 = 524,288 bytes."""
    raw = np.zeros((512, 512), dtype="<u2").tobytes()
    assert len(raw) == 524288
    geometry = JEOLControl._camera_frame_geometry(raw, _screen_camera_settings())
    assert geometry == (512, 512, "ImagingArea")


def test_a_binned_imaging_area_is_divided_by_the_binning():
    raw = np.zeros((256, 256), dtype="<u2").tobytes()
    geometry = JEOLControl._camera_frame_geometry(
        raw, _screen_camera_settings(Width=2, Height=2))
    assert geometry == (256, 256, "ImagingArea/BinningSize")


def test_image_size_still_wins_when_it_matches():
    """TVCAM_B: its read-out is ImageSize, and that must not change."""
    settings = {
        "OutputImageInformation": {"ImageSize": {"Width": 2048, "Height": 2048}},
        "ImagingArea": {"X": 1820, "Y": 644, "Width": 2048, "Height": 2048},
    }
    raw = np.zeros((2048, 2048), dtype="<u2").tobytes()
    assert JEOLControl._camera_frame_geometry(raw, settings)[2] == "ImageSize"


def test_a_frame_matching_neither_geometry_is_still_refused():
    """Nothing is guessed: no exact match, and the decoder refuses."""
    raw = np.zeros(1000, dtype="<u2").tobytes()
    width, height, _ = JEOLControl._camera_frame_geometry(raw, _screen_camera_settings())
    with pytest.raises(RuntimeError, match="Refusing to reshape"):
        JEOLControl._decode_camera_frame(raw, width, height)


def test_the_reply_carries_the_illumination_verbatim():
    """The client keys the ED calibration on it (2026-11-22)."""
    image = np.zeros((2048, 2048), dtype="<u2")
    control = _control(_FakeCamera(raw=image.tobytes()), mode=("MAG", 2), imaging=1)
    control._eos.GetProbeMode = lambda: [0, "TEM"]
    out = control.acquire_ed(0.1)
    assert out["imaging_mode"] == "STEM"
    assert out["function_mode_raw"] == [2, "MAG"]
    assert out["probe_mode_raw"] == [0, "TEM"]


def test_a_failed_illumination_read_is_none_not_a_guess():
    image = np.zeros((2048, 2048), dtype="<u2")
    control = _control(_FakeCamera(raw=image.tobytes()))
    out = control.acquire_ed(0.1)          # the fake EOS has no GetProbeMode
    assert out["probe_mode_raw"] is None and out["imaging_mode"] == "TEM"


# --- per-call timing (2026-11-27) ------------------------------------------


def test_the_camera_frame_and_its_reply_time_each_call():
    """The real ``_read_camera_frame`` and ``_diffraction_reply``: every camera
    call and every per-pattern read is timed on its own, in order."""
    camera = _FakeCamera(raw=np.zeros((2048, 2048), dtype="<u2").tobytes())
    control = _control(camera)
    calls = []
    image, settings, actual_us, output = control._read_camera_frame(
        camera, CAMERA, 0.05, calls=calls)
    control._diffraction_reply(CAMERA, image, settings, actual_us, output, calls=calls)
    names = [n for n, _ in calls]
    assert names == ["camera.livestart", "camera.set_exposure", "camera.get_settings",
                     "camera.snapshot", "camera.livestop", "camera.decode",
                     "reply.camera_length", "reply.high_tension", "reply.illumination"]
    assert all(t >= 0 for _, t in calls)


def test_without_a_call_list_nothing_changes():
    camera = _FakeCamera(raw=np.zeros((2048, 2048), dtype="<u2").tobytes())
    control = _control(camera)
    control.acquire_ed(0.1)
    assert camera.events == ["livestart", "snapshot", "livestop"]
