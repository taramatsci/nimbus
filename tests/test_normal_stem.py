"""Return to normal STEM (SOP 6.11), against the mock's measured F200 optics:
FLC global, BA1/BA2 shared, CL stig and PLA per mode."""

from __future__ import annotations

import json

from nimbus.microscopes.mock import MockMicroscope
from nimbus.alignments.nanobeam.normal_stem import (
    baseline_from_snapshot,
    capture_baseline,
    load_baseline,
    return_to_normal_stem,
    save_baseline,
)


def _aligned(scope):
    """The column as left on 2026-11-16 (values from the end of s12)."""
    for name, value in {"CL1": 0x67C0, "CL2": 0x8515, "CL3": 0xA419, "CM": 0x4000}.items():
        scope.set_flc_for_test(name, value)
    scope.select_function_mode("Alignment")
    scope.set_deflector("BA1", 0x7DD2, 0x74E0)
    scope.set_deflector("BA2", 0x6405, 0x83BC)
    scope.set_deflector("CL_STIG", 0x8C00, 0x80C0)
    scope.select_function_mode("MAG")
    scope.set_deflector("PLA", 0x7F86, 0x8039)
    return scope


def test_capture_reads_both_modes_and_ends_where_it_started():
    scope = MockMicroscope()
    scope.select_function_mode("MAG")
    baseline = capture_baseline(scope)
    assert set(baseline["modes"]) == {"Alignment", "MAG"}
    assert baseline["shared"]["BA1"] == [0x7800, 0x7EE0]
    assert baseline["modes"]["Alignment"]["PLA"] == [0x8000, 0x8000]
    assert scope.get_function_mode()["name"] == "MAG"
    assert "warnings" not in baseline


def test_capture_warns_when_the_column_is_not_in_normal_stem():
    baseline = capture_baseline(_aligned(MockMicroscope()))
    assert any("under FLC" in w for w in baseline["warnings"])


def test_return_releases_every_lens_and_restores_every_deflector():
    baseline = capture_baseline(MockMicroscope())
    scope = _aligned(MockMicroscope())
    report = return_to_normal_stem(scope, baseline)
    assert report["complete"], report
    assert sorted(report["released"]) == ["CL1", "CL2", "CL3", "CM"]
    for mode in ("Alignment", "MAG"):
        scope.select_function_mode(mode)
        state = scope.get_optics_state()
        assert not any(lens["flc"] for lens in state["lenses"].values())
        for name, want in baseline["modes"][mode].items():
            assert state["deflectors"][name] == want
        for name, want in baseline["shared"].items():
            assert state["deflectors"][name] == want
    assert scope.get_function_mode()["name"] == "MAG"


def test_large_deflector_moves_are_made_in_capped_writes():
    """BA1 Y 74E0 -> 7EE0 is 0xA00, over the 0x480 cap: several writes."""
    baseline = capture_baseline(MockMicroscope())
    scope = _aligned(MockMicroscope())
    scope.calls.clear()
    return_to_normal_stem(scope, baseline)
    ba1 = [kw for name, kw in scope.calls if name == "set_deflector" and kw["name"] == "BA1"]
    assert len(ba1) >= 3


def test_a_mode_the_baseline_does_not_cover_is_left_and_reported():
    """The 2026-11-16 session.json gives MAG only (its s01 snapshot)."""
    fresh = MockMicroscope()
    fresh.select_function_mode("MAG")  # the F200 reports STEM MAG as 'MAG'
    mag_only = baseline_from_snapshot(fresh.get_optics_state())
    scope = _aligned(MockMicroscope())
    scope.select_function_mode("Alignment")
    stig = scope.get_optics_state()["deflectors"]["CL_STIG"]
    report = return_to_normal_stem(scope, mag_only)
    assert report["not_covered"] == ["Alignment"]
    scope.select_function_mode("Alignment")
    assert scope.get_optics_state()["deflectors"]["CL_STIG"] == stig  # untouched


def test_a_baseline_loads_from_a_file_or_from_a_session_json(tmp_path):
    scope = MockMicroscope()
    saved = save_baseline(capture_baseline(scope), tmp_path / "b.json")
    assert set(load_baseline(saved)["modes"]) == {"Alignment", "MAG"}
    session = tmp_path / "session.json"
    session.write_text(json.dumps({"s01_snapshot": {"optics": scope.get_optics_state()}}))
    loaded = load_baseline(session)
    assert list(loaded["modes"]) == [scope.get_function_mode()["name"]]
    assert "s01_snapshot" in loaded["source"]


def test_the_operator_is_asked_for_aperture_probe_size_and_haadf():
    asked = []
    return_to_normal_stem(_aligned(MockMicroscope()), capture_baseline(MockMicroscope()),
                          ask=lambda p: asked.append(p) or "done")
    text = " ".join(asked)
    assert "condenser aperture" in text and "probe size" in text and "HAADF" in text
