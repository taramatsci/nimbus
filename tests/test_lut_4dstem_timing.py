"""Per-call timing of LUT 4D-STEM points (2026-11-27): the summary, the archive."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.processing.point_timing import PointTimings, format_summary


def _beam(handler=1.0, call=1.3, calls=None):
    return {"handler_s": handler, "client_call_s": call, "client_decode_s": 0.01,
            "calls_s": calls if calls is not None else [
                ["mdp.set_lut", 0.3], ["mdp.livestart", 0.1], ["mdp.get_lut_position", 0.05],
                ["camera.snapshot", 0.4], ["mdp.get_lut_position", 0.05]]}


def test_transport_is_the_round_trip_minus_the_server():
    t = PointTimings()
    row = t.add(_beam(handler=1.0, call=1.3), started=10.0, write_s=0.02)
    assert row["transport"] == pytest.approx(0.3)
    assert np.isnan(row["period"])                 # no previous start yet
    row = t.add(_beam(), started=12.2, write_s=0.02)
    assert row["period"] == pytest.approx(2.2)


def test_calls_are_summed_per_point_and_sorted_slowest_first():
    t = PointTimings()
    for i in range(5):
        t.add(_beam(), started=float(i))
    summary = t.summary()
    names = [c["name"] for c in summary["calls"]]
    assert names[0] == "camera.snapshot" and names[1] == "mdp.set_lut"
    lut = next(c for c in summary["calls"] if c["name"] == "mdp.get_lut_position")
    assert lut["median_s"] == pytest.approx(0.1) and lut["per_point"] == 2
    # 1.0 s on the server, 0.9 s in timed calls.
    assert summary["untimed_server"]["median_s"] == pytest.approx(0.1)


def test_an_old_server_is_named_not_shown_as_an_empty_table():
    t = PointTimings()
    t.add({"camera_call_s": 0.7}, started=0.0)
    summary = t.summary()
    assert summary["points_with_call_timing"] == 0 and "re-stage" in summary["note"].lower()
    text = format_summary(summary)
    assert "staged before 2026-11-27" in text


def test_the_console_table_lists_per_point_then_calls():
    t = PointTimings()
    for i in range(3):
        t.add(_beam(), started=float(i), write_s=0.02)
    text = format_summary(t.summary())
    assert text.splitlines()[0].startswith("Timing over 3 point(s)")
    assert "transport (round trip - server)" in text
    assert "mdp.get_lut_position" in text and "x2" in text
    assert "(server time in no timed call)" in text



def test_a_call_on_few_points_says_so_and_shows_its_own_cost():
    """2026-11-30: a once-per-hold setter read as running every point."""
    t = PointTimings()
    for i in range(4):
        calls = [["mdp.set_lut", 0.3], ["camera.snapshot", 0.2]]
        if i == 0:
            calls.append(["mdp.set_dwell", 0.016])
        t.add(_beam(handler=0.6, calls=calls), started=float(i))
    summary = t.summary()
    dwell = next(c for c in summary["calls"] if c["name"] == "mdp.set_dwell")
    assert dwell["points_run"] == 1 and dwell["median_s"] == pytest.approx(0.016)
    lines = format_summary(summary).splitlines()
    assert any("mdp.set_dwell" in line and line.endswith("on 1/4") for line in lines)
    assert not any("mdp.set_lut" in line and "on " in line.split("mdp.set_lut")[1]
                   for line in lines)


SAMPLE = "fkf-au-20261118-01"


def test_a_scan_archives_the_timings(tmp_path):
    import zarr

    from nimbus.experiments.lut_4dstem import run_lut_4dstem
    from nimbus.microscopes.mock import DetectorMockMicroscope
    from nimbus.microscopes.specimen_sim import SpecimenPhantom

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    result = run_lut_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05,
                            survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3,
                            ed_binning=2, data_root=tmp_path, detector_settle_s=0.0)
    assert result.timing["points"] == int(result.done.sum()) == 16
    assert result.timing["points_with_call_timing"] == 16
    (store,) = list(tmp_path.rglob("*.zarr"))
    acq = zarr.open_group(str(store), mode="r")[
        "entry/measurement/event_00000/diffraction_4d/acquisition"]
    raw = acq.attrs.get("_field_call_timings")
    if raw is None:
        raw = acq["call_timings"][...].item()
    summary = json.loads(raw if isinstance(raw, str) else raw.decode())
    assert {c["name"] for c in summary["calls"]} == {"mock.place_beam", "mock.frame"}
    for name in ("seconds_server", "seconds_transport", "seconds_write"):
        values = np.asarray(acq[name][...])
        assert values.shape == (4, 4) and np.isfinite(values).all(), name
    period = np.asarray(acq["seconds_period"][...])
    assert np.isfinite(period).sum() == 15          # the first point has no previous start
    # The first point is timed at its call, not after the cube is built: setup
    # once put ~0.4 s into it, so its time was nothing like its call's.
    per_point = np.asarray(acq["seconds_per_point"][...])
    server = np.asarray(acq["seconds_server"][...])
    assert per_point[0, 0] < server[0, 0] + 0.05
