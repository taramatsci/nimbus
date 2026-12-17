"""Where a real-space scale came from, and when it is not a specimen distance (2.2.1).

Every real-space axis before 2.2.1 was the instrument's own scale for the
magnification, unmarked. On the F200 that scale is 8-10 % off in normal STEM,
and with CM under free lens control it is wrong by up to 1.7x and ignores the
scan rotation CM adds (2026-12-11). The archive now says which scale it is, and
says so loudly when CM is under free lens control. Nothing here changes where
the beam goes: that waits for the scan-calibration store (a later release).
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.metadata.conventions import pixel_size_caveat, pixel_size_source
from nimbus.metadata.snapshot import acquisition_snapshot
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.types import HAADFFrame
from nimbus.nxem import build_nxem_tree

CM_FLC = {"lenses": {"CM": {"value": 0x8000, "flc": True}}}
CM_PRESET = {"lenses": {"CM": {"value": 0x0000, "flc": False}}}


def _frame(source):
    return HAADFFrame(image=np.zeros((8, 8)), pixel_size_m=0.651e-9, unit="m",
                      pixel_size_source=source)


def test_the_source_is_one_of_the_closed_set():
    assert pixel_size_source(_frame("vendor_reported")) == "vendor_reported"
    assert pixel_size_source(_frame(None)) == "unknown"
    assert pixel_size_source(_frame("guessed")) == "unknown"
    assert pixel_size_source(object()) == "unknown"


def test_the_caveat_is_said_only_with_cm_under_free_lens_control():
    text = pixel_size_caveat("vendor_reported", CM_FLC)
    assert "CM is under free lens control at 0x8000" in text
    assert "not measured at it" in text and "not specimen distances" in text
    assert "rotat" in text
    assert pixel_size_caveat("unknown", CM_FLC) is not None
    assert pixel_size_caveat("vendor_reported", CM_PRESET) is None
    assert pixel_size_caveat("vendor_reported", None) is None
    assert pixel_size_caveat("vendor_reported", {"lenses": {}}) is None
    # A measured scale is the remedy, so it carries no caveat.
    assert pixel_size_caveat("measured", CM_FLC) is None


def _tree(frame, optics_state):
    mic = MockMicroscope(rng=np.random.default_rng(0))
    snap = acquisition_snapshot(mic, sample_id="fkf-si-20261214-01")
    snap["optics_state"] = optics_state
    return build_nxem_tree(snap, haadf=frame)


def test_the_archive_says_where_the_metres_came_from():
    tree = _tree(_frame("vendor_reported"), CM_PRESET)
    acquisition = tree.get("/entry/measurement/event/image/acquisition")
    assert acquisition.nx_class == "NXcollection"
    assert acquisition.children["pixel_size_source"].value == "vendor_reported"
    assert "pixel_size_caveat" not in acquisition.children
    # The axes themselves are unchanged: still metres at the reported scale.
    axis = tree.get("/entry/measurement/event/image/image_2d").children["axis_i"]
    assert axis.units == "m" and axis.value[1] == pytest.approx(0.651e-9)


def test_with_cm_under_free_lens_control_the_archive_says_the_metres_are_not_the_specimens():
    tree = _tree(_frame("vendor_reported"), CM_FLC)
    acquisition = tree.get("/entry/measurement/event/image/acquisition")
    assert "0x8000" in acquisition.children["pixel_size_caveat"].value


def test_a_frame_without_a_scale_gets_no_source():
    frame = HAADFFrame(image=np.zeros((8, 8)), pixel_size_m=None, unit="m")
    tree = _tree(frame, CM_FLC)
    image = tree.get("/entry/measurement/event/image")
    assert "acquisition" not in image.children


def test_the_jeol_client_marks_its_scale_vendor_reported():
    from nimbus.microscopes.jeol.base import _vendor_reported

    assert _vendor_reported(0.651e-9) == "vendor_reported"
    assert _vendor_reported(None) is None


def test_a_lut_scan_with_cm_under_free_lens_control_says_so_beside_its_scan_axes(tmp_path):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem
    from nimbus.microscopes.mock import DetectorMockMicroscope
    from nimbus.microscopes.specimen_sim import SpecimenPhantom
    from nimbus.tools.plot_4d import CUBE, _archive

    import h5py

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.set_lens_flc("CM", 0x8000)
    result = run_lut_4dstem(
        scope, sample_id="fkf-au-20261120-01", scan_shape=(3, 3), ed_exposure=0.05,
        survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
        data_root=tmp_path / "data", detector_settle_s=0.0)
    with h5py.File(_archive(result.directory), "r") as h:
        acq = h[f"{CUBE}/acquisition"]

        def text(name):
            raw = acq[name][()] if name in acq else acq.attrs.get(f"_field_{name}")
            return raw.decode() if isinstance(raw, bytes) else str(raw)

        assert text("scan_axes_scale_source") == "unknown"     # the mock reports none
        note = text("scan_axes_note")
        assert "metres from the MDP survey's pixel size" in note
        assert "CM is under free lens control at 0x8000" in note
