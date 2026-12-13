"""The JEOL state snapshot is honest about the mode the column is in.

Two readouts describe nothing in some modes, and both look like values:

- **STEM ALIGN.** On the F200 (2026-11-09) ``GetMagValue`` read x150M and
  ``GetStemCamValue`` 'x20k'. Archived, x150M is a plausible magnification, and
  the pixel size derived from it (1 / (2560 x 1.5e8) = 2.6 pm) passes the
  plausibility bounds -- so the beam would be placed on it too.
- **Probe mode in STEM.** ``GetProbeMode`` read ``[0, 'TEM']`` while the column
  was in STEM (2026-08-11); its meaning there is unestablished.

Each is recorded as unavailable with what was read, never as a value.
"""

from __future__ import annotations

import warnings

import pytest

from nimbus.microscopes.jeol import F200Microscope
from nimbus.microscopes.transport import InProcessTransport
from nimbus.servers.jeol.server import JEOLControl, _is_stem_align


class _EOS:
    """An EOS3 in a stated imaging/function mode, reading what the F200 read."""

    _NAMES = {0: ("MAG", "MAG2", "LowMAG", "SAMAG", "DIFF"),
              1: ("Alignment", "SM-LMAG", "MAG", "AMAG", "uuDIFF", "Rocking")}

    def __init__(self, imaging=1, index=0, probe=(0, "TEM")):
        self.imaging, self.index, self.probe = imaging, index, probe

    def GetTemStemMode(self):  # noqa: N802 - vendor spelling
        return self.imaging

    def GetFunctionMode(self):  # noqa: N802
        return [self.index, self._NAMES[self.imaging][self.index]]

    def GetProbeMode(self):  # noqa: N802
        return list(self.probe)

    def GetMagValue(self):  # noqa: N802
        if self.imaging == 1 and self.index == 0:
            return [150000000, "x", "x150M"]
        return [120000, "x", "x120k"]

    def GetStemCamValue(self):  # noqa: N802
        if self.imaging == 1 and self.index == 0:
            return ["x20k"]
        return [60, "mm", "60mm"]

    def GetSpotSize(self):  # noqa: N802
        return 7


def _server(eos):
    """A JEOLControl with only EOS3; every other service's read fails, which
    the reader records as unavailable rather than raising."""
    control = JEOLControl.__new__(JEOLControl)
    control._eos = eos
    return control


# --- the server ---------------------------------------------------------------


def test_align_is_established_only_in_stem():
    assert _is_stem_align("STEM", 0) is True
    assert _is_stem_align("STEM", 2) is False
    assert _is_stem_align("TEM", 0) is False  # index 0 is MAG in TEM
    assert _is_stem_align(None, 0) is None
    assert _is_stem_align("STEM", None) is None


def test_in_stem_align_magnification_and_camera_length_are_not_values():
    state = _server(_EOS(imaging=1, index=0)).get_instrument_state()
    why = state["_unavailable"]

    assert state["magnification"] is None
    assert "camera_length_nm" not in state
    for field, shown in (("magnification", "x150M"), ("camera_length", "x20k")):
        assert "STEM ALIGN" in why[field] and shown in why[field]


def test_in_stem_mag_they_are_read_as_before():
    state = _server(_EOS(imaging=1, index=2)).get_instrument_state()
    assert state["magnification"] == 120000.0
    assert state["camera_length_nm"] == pytest.approx(60e6)
    assert "magnification" not in state["_unavailable"]


def test_probe_mode_is_sent_verbatim():
    state = _server(_EOS(imaging=1, index=2, probe=(0, "TEM"))).get_instrument_state()
    assert state["probe_mode_raw"] == [0, "TEM"]


class _Detector:
    def get_detectorsetting(self):
        return {"OutputImageInformation": {
            "PixelsPerMeter": {"Horizontal": 2560.0, "Vertical": 2560.0}}}


class _Optics:
    """Just what ``_pixel_size_m`` reads."""

    _PIXEL_SIZE_BOUNDS_M = JEOLControl._PIXEL_SIZE_BOUNDS_M

    def __init__(self, eos):
        self._eos = eos

    def _haadf(self):
        return _Detector(), "HAADF"


def test_no_pixel_size_in_stem_align():
    """2.6 pm is inside the bounds, so only the mode can refuse it."""
    lo, hi = JEOLControl._PIXEL_SIZE_BOUNDS_M
    assert lo < 1 / (2560.0 * 1.5e8) < hi

    assert JEOLControl._pixel_size_m(_Optics(_EOS(imaging=1, index=0)), (512, 512)) is None


def test_pixel_size_in_stem_mag_is_unchanged():
    size = JEOLControl._pixel_size_m(_Optics(_EOS(imaging=1, index=2)), (512, 512))
    assert size == pytest.approx(1 / (2560.0 * 120000))


# --- the client ---------------------------------------------------------------


def _f200(state):
    handlers = {
        "identify": lambda msg: {"model": "f200", "gun_type": 3, "offline": False},
        "get_instrument_state": lambda msg: dict(state),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # no build reported: stale-server warning
        return F200Microscope(InProcessTransport(handlers))


def test_probe_mode_is_archived_in_tem():
    state = _f200({"imaging_mode": "TEM", "probe_mode_raw": [2, "NBD"]}).get_instrument_state()
    assert state["probe_mode"] == "NBD"
    assert "probe_mode" not in state.get("_unavailable", {})


def test_probe_mode_in_stem_is_unavailable_with_the_reading_quoted():
    state = _f200({"imaging_mode": "STEM", "probe_mode_raw": [0, "TEM"]}).get_instrument_state()
    assert state["probe_mode"] is None
    why = state["_unavailable"]["probe_mode"]
    assert "[0, 'TEM']" in why and "unestablished" in why


def test_probe_mode_with_no_imaging_mode_is_not_interpreted():
    state = _f200({"imaging_mode": None, "probe_mode_raw": [2, "NBD"]}).get_instrument_state()
    assert state["probe_mode"] is None
    assert "imaging mode is unknown" in state["_unavailable"]["probe_mode"]


def test_a_server_without_probe_mode_is_named_stale():
    state = _f200({"imaging_mode": "TEM"}).get_instrument_state()
    assert "re-stage" in state["_unavailable"]["probe_mode"]


def test_a_failed_read_keeps_its_reason_under_the_field_name():
    """The archive looks reasons up by field name; the server keys them by the
    vendor-unit name it read under, so they used to be lost."""
    state = _f200({
        "imaging_mode": "STEM",
        "probe_mode_raw": [0, "TEM"],
        "_unavailable": {"camera_length_nm": "RuntimeError: EOS fault",
                         "rotation_deg": "RuntimeError: scan fault"},
    }).get_instrument_state()
    why = state["_unavailable"]
    assert why["camera_length"] == "RuntimeError: EOS fault"
    assert why["rotation"] == "RuntimeError: scan fault"
    assert "camera_length_nm" not in why


def test_the_align_reasons_reach_the_snapshot():
    """End to end through the snapshot: the null and its reason, not x150M."""
    from nimbus.metadata.snapshot import acquisition_snapshot, unavailable_reason

    client = _f200(_server(_EOS(imaging=1, index=0)).get_instrument_state())

    class _StateOnly:
        """Only InstrumentState, so the snapshot asks nothing else."""

        def get_instrument_state(self):
            return client.get_instrument_state()

    snapshot = acquisition_snapshot(_StateOnly(), sample_id="fkf-au-20261113-01",
                                    vendor="jeol")

    assert snapshot["instrument_state"]["magnification"] is None
    assert "instrument_state.magnification" in snapshot["nulls"]
    assert "x150M" in unavailable_reason(snapshot, "instrument_state.magnification")
    assert "x20k" in unavailable_reason(snapshot, "instrument_state.camera_length")
    assert "[0, 'TEM']" in unavailable_reason(snapshot, "instrument_state.probe_mode")


# --- spot size under FLC (F200, 2026-11-16) ------------------------------------


class _Lens3:
    def __init__(self, flc):
        self.flc = flc  # lens id -> [state, value]

    def GetFLCInfo(self, lens_id):  # noqa: N802
        return list(self.flc.get(lens_id, [0, 0]))


def test_the_server_sends_the_condenser_flc_state_verbatim():
    control = _server(_EOS(imaging=1, index=0))
    control._lens = _Lens3({0: [1, 0x67C0], 1: [0, 0x8515]})
    state = control.get_instrument_state()
    assert state["condenser_flc_raw"] == {"CL1": [1, 0x67C0], "CL2": [0, 0x8515]}


def test_spot_size_under_flc_is_unavailable_with_the_index_and_lenses_quoted():
    """The kept alignment of 2026-11-16: spot 1 (index 0), CL1/CL2 under FLC."""
    state = _f200({"imaging_mode": "STEM", "probe_mode_raw": [0, "TEM"], "probe": 0,
                   "condenser_flc_raw": {"CL1": [1, 0x67C0], "CL2": [1, 0x8515]}}
                  ).get_instrument_state()
    assert state["probe"] is None
    why = state["_unavailable"]["probe"]
    assert "index 0" in why and "CL1/CL2 under FLC" in why
    assert "0x67c0" in why and "0x8515" in why


def test_spot_size_off_flc_is_archived_as_read():
    state = _f200({"imaging_mode": "STEM", "probe_mode_raw": [0, "TEM"], "probe": 9,
                   "condenser_flc_raw": {"CL1": [0, 0xFFFF], "CL2": [0, 0x68F6]}}
                  ).get_instrument_state()
    assert state["probe"] == 9
    assert "probe" not in state.get("_unavailable", {})


def test_an_older_server_leaves_spot_size_as_read():
    state = _f200({"imaging_mode": "STEM", "probe_mode_raw": [0, "TEM"], "probe": 9}
                  ).get_instrument_state()
    assert state["probe"] == 9
