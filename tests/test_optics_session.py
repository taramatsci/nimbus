"""OpticsSession: step caps, per-mode baselines, and putting the column back.

Run against ``MockMicroscope``, whose optics reproduce the F200 as measured:
BA1/BA2 shared between MAG and ALIGN; CL stigmator and PLA per mode
(2026-11-09); **FLC global** -- one switch and one value per lens, used in
every mode, each mode on its own preset when released (2026-11-16).
"""

from __future__ import annotations

import warnings

import pytest

from nimbus.microscopes.capabilities import OpticsControl
from nimbus.microscopes.mock import MockMicroscope
from nimbus.alignments.optics_session import (
    DEFAULT_OLF_ROCK,
    STEP_CAPS,
    OpticsSession,
    OpticsStepError,
)


def _scope(mode="MAG"):
    scope = MockMicroscope()
    scope.select_function_mode(mode)
    return scope


def test_the_mock_satisfies_the_protocol():
    assert isinstance(MockMicroscope(), OpticsControl)


def test_a_write_within_the_cap_lands_and_is_recorded():
    scope = _scope()
    with OpticsSession(scope) as optics:
        optics.nudge_deflector("BA1", dx=0x10, why="centre the probe")
        assert scope.get_optics_state()["deflectors"]["BA1"] == [0x7810, 0x7EE0]
    assert optics.events[0]["why"] == "centre the probe"
    assert optics.events[0]["before"] == [0x7800, 0x7EE0]


def test_a_write_over_the_cap_is_refused_before_it_reaches_the_microscope():
    scope = _scope()
    with OpticsSession(scope) as optics:
        with pytest.raises(OpticsStepError, match="over the cap"):
            optics.set_lens("CM", STEP_CAPS["CM"] + 0x10)
    assert not any(call[0] == "set_lens_flc" for call in scope.calls)


def test_a_large_move_is_several_capped_writes():
    scope = _scope()
    with OpticsSession(scope) as optics:
        for _ in range(4):
            optics.nudge_lens("CM", STEP_CAPS["CM"], why="CM ramp")
        assert scope.get_optics_state()["lenses"]["CM"]["value"] == 4 * STEP_CAPS["CM"]


def test_lenses_are_released_and_deflectors_written_back_on_exit():
    scope = _scope()
    start = scope.get_optics_state()
    with OpticsSession(scope) as optics:
        optics.nudge_lens("CL3", -0x100)
        optics.nudge_lens("CM", 0x100)
        optics.nudge_deflector("BA2", dy=0x40)
        optics.nudge_deflector("PLA", dx=0x20)
    end = scope.get_optics_state()
    assert optics.restore_report.complete, optics.restore_report
    assert end["lenses"]["CL3"] == start["lenses"]["CL3"] == {"value": 0xAC00, "flc": False}
    assert end["lenses"]["CM"]["flc"] is False
    assert end["deflectors"] == start["deflectors"]


def test_restore_runs_when_the_workflow_raises_and_the_error_still_propagates():
    scope = _scope()
    with pytest.raises(ZeroDivisionError):
        with OpticsSession(scope) as optics:
            optics.nudge_lens("CM", 0x100)
            1 / 0
    assert scope.get_optics_state()["lenses"]["CM"] == {"value": 0, "flc": False}
    assert optics.restore_report.complete


def test_every_mode_the_run_touched_is_restored_from_its_own_baseline():
    """The ALIGN -> MAG copy of the SOP: per-mode values in both modes."""
    scope = _scope("Alignment")
    align_start = scope.get_optics_state()
    with OpticsSession(scope) as optics:
        optics.nudge_lens("CM", 0x100, why="CM ramp in ALIGN")
        optics.nudge_deflector("CL_STIG", dx=0x20)
        optics.nudge_deflector("BA1", dy=-0x40)  # shared
        optics.select_function_mode("MAG", why="copy to MAG")
        mag_start = optics._baselines[("STEM", 2)]
        optics.nudge_lens("CM", 0x100, why="copy CM into MAG")
        optics.nudge_deflector("PLA", dx=0x30, why="centre the pattern")
    # Ends in the mode it started in.
    assert scope.get_function_mode()["index"] == 0
    assert scope.get_optics_state()["lenses"] == align_start["lenses"]
    assert scope.get_optics_state()["deflectors"] == align_start["deflectors"]
    scope.select_function_mode("MAG")
    mag_now = scope.get_optics_state()
    assert mag_now["lenses"]["CM"] == {"value": 0, "flc": False}
    assert mag_now["deflectors"]["PLA"] == mag_start["deflectors"]["PLA"]
    assert optics.restore_report.complete, optics.restore_report


def test_shared_deflectors_come_from_the_first_snapshot_not_a_later_mode():
    """MAG's baseline was taken after BA1 had already moved in ALIGN."""
    scope = _scope("Alignment")
    with OpticsSession(scope) as optics:
        optics.nudge_deflector("BA1", dx=0x100)
        optics.select_function_mode("MAG")
        assert optics._baselines[("STEM", 2)]["deflectors"]["BA1"] == [0x7900, 0x7EE0]
    assert scope.get_optics_state()["deflectors"]["BA1"] == [0x7800, 0x7EE0]


def test_a_write_that_does_not_land_raises_and_restore_reports_what_it_could_not_fix():
    scope = _scope()
    with pytest.warns(RuntimeWarning, match="NOT fully restored"):
        with OpticsSession(scope) as optics:
            optics.nudge_deflector("BA1", dx=0x10)
            scope.optics_drop_writes.add("BA1")
            with pytest.raises(RuntimeError, match="did not take"):
                optics.nudge_deflector("BA1", dx=0x10)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                report = optics.restore()
    assert not report.complete
    assert "deflector:BA1" in report.mismatches
    assert any("BA1" in e for e in report.errors)
    assert caught == []  # restore() itself reports, __exit__ is what warns


def test_exit_warns_loudly_when_the_column_is_not_back():
    scope = _scope()
    with pytest.warns(RuntimeWarning, match="NOT fully restored"):
        with OpticsSession(scope) as optics:
            optics.nudge_lens("CM", 0x100)
            scope.optics_drop_writes.add("CM")


def test_a_session_will_not_start_if_it_cannot_read_what_it_might_change():
    scope = _scope()
    scope.optics_fail_reads.add("CL3")
    with pytest.raises(RuntimeError, match="cannot be restored"):
        with OpticsSession(scope):
            pass


def test_headroom_warning_near_the_end_of_the_deflector_range():
    scope = _scope()
    scope._shared_deflectors["BA1"] = [0x4100, 0x7EE0]
    with OpticsSession(scope) as optics:
        with pytest.warns(RuntimeWarning, match="end of its range"):
            optics.nudge_deflector("BA1", dx=-0x200)


def test_a_knob_without_a_cap_is_refused():
    scope = _scope()
    caps = dict(STEP_CAPS)
    del caps["PLA"]
    with OpticsSession(scope, step_caps=caps) as optics:
        with pytest.raises(OpticsStepError, match="no step cap"):
            optics.nudge_deflector("PLA", dx=1)


def test_writes_outside_a_session_are_refused():
    optics = OpticsSession(_scope())
    with pytest.raises(RuntimeError, match="context manager"):
        optics.nudge_lens("CM", 0x10)


# --- OLf: rocked for the tilt check, never used to focus -------------------


def test_olf_rocks_within_the_window_and_is_put_back():
    scope = _scope("Alignment")
    with OpticsSession(scope) as optics:
        with optics.olf_rocked(+0x200, why="tilt check"):
            assert scope.get_optics_state()["lenses"]["OLf"] == {"value": 0x8217, "flc": True}
        assert scope.get_optics_state()["lenses"]["OLf"] == {"value": 0x8017, "flc": False}
    assert optics.restore_report.complete


def test_olf_above_the_operators_maximum_is_refused_before_it_is_written():
    """No fixed window (2026-12-11): the bound is the maximum OLf the operator gives."""
    scope = _scope("Alignment")
    with OpticsSession(scope, olf_max=0x8017 + 0x1000) as optics:
        with optics.olf_rocked(+0x1000):          # exactly at the maximum: allowed
            assert scope.get_optics_state()["lenses"]["OLf"]["value"] == 0x9017
        scope.calls.clear()
        with pytest.raises(OpticsStepError, match="above the maximum OLf"):
            with optics.olf_rocked(+0x1001):
                pass
    assert not any(c[0] == "set_lens_flc" and c[1]["name"] == "OLf" for c in scope.calls)


def test_olf_has_no_fixed_window_or_step_cap():
    """The old 0x300 window and 0x2000 ceiling are gone: 0x300 is only the default rock."""
    assert "OLf" not in STEP_CAPS
    scope = _scope("Alignment")
    with OpticsSession(scope) as optics:
        assert optics.olf_rock == DEFAULT_OLF_ROCK and optics.olf_max is None
        optics.set_olf_rock(0x3000)                  # past the old ceiling
        with optics.olf_rocked(-0x3000):
            assert scope.get_optics_state()["lenses"]["OLf"]["value"] == 0x8017 - 0x3000
        with pytest.raises(ValueError):
            optics.set_olf_rock(0)


def test_olf_held_condensed_stays_until_it_is_returned():
    """Per-CM loop 3.7-3.9: condensed with OLf, held across BA2/BA1, then back."""
    scope = _scope("Alignment")
    with OpticsSession(scope, olf_max=0x9000) as optics:
        assert optics.olf_reference == 0x8017
        optics.hold_olf(0x8817, why="condense")
        optics.nudge_deflector("BA1", dx=0x10)       # other work: OLf stays held
        assert scope.get_optics_state()["lenses"]["OLf"] == {"value": 0x8817, "flc": True}
        optics.return_olf()
        assert scope.get_optics_state()["lenses"]["OLf"] == {"value": 0x8017, "flc": False}
        assert optics.return_olf() is None           # already there: nothing written
        with pytest.raises(OpticsStepError, match="above the maximum"):
            optics.hold_olf(0x9001)


def test_olf_moved_on_the_panel_is_returned_by_writing_the_reference():
    """The operator condensed with the knob (off FLC): a release would keep their value."""
    scope = _scope("Alignment")
    # On restore the release goes back to the panel, which nimbus cannot turn:
    # the operator's knob value. The restore says so.
    with pytest.warns(RuntimeWarning, match="lens:OLf"):
        with OpticsSession(scope) as optics:
            scope.set_lens_for_test("OLf", 0x8A00)
            optics.return_olf()
            assert scope.get_optics_state()["lenses"]["OLf"] == {"value": 0x8017, "flc": True}


def test_olf_is_put_back_even_when_the_observation_fails():
    scope = _scope("Alignment")
    with OpticsSession(scope) as optics:
        with pytest.raises(ZeroDivisionError):
            with optics.olf_rocked(-0x100):
                1 / 0
        assert scope.get_optics_state()["lenses"]["OLf"]["flc"] is False


def test_the_tilt_check_sees_a_tilt_error_through_the_session():
    """SOP 6.2 end to end on the simulator: rock OLf, watch the probe move."""
    from nimbus.alignments.nanobeam.observers import CameraObserver

    def rock_shift(scope):
        camera = CameraObserver(scope)
        with OpticsSession(scope) as optics:
            with optics.olf_rocked(+0x300):
                a = camera.observe("probe")
            with optics.olf_rocked(-0x300):
                b = camera.observe("probe")
        assert a.usable and b.usable
        return ((a.values["dx_px"] - b.values["dx_px"]) ** 2
                + (a.values["dy_px"] - b.values["dy_px"]) ** 2) ** 0.5

    aligned = _scope("Alignment")
    tilted = _scope("Alignment")
    tilted.set_deflector("BA2", 0x6A90 + 0x200, 0x854C)
    # A defocused probe is ~18 px across at this rock, so its centroid
    # wanders ~0.6 px on noise alone; the controller's tolerance must allow
    # for that. The tilted beam moves ten times further.
    assert rock_shift(aligned) < 1.5
    assert rock_shift(tilted) > 5


# --- keep(): a finished alignment is left on the column ----------------------


def test_keep_leaves_the_changes_when_the_session_ends_normally():
    scope = _scope()
    with OpticsSession(scope) as optics:
        optics.nudge_lens("CM", 0x100)
        optics.keep()
    assert optics.restore_report.kept
    assert scope.get_optics_state()["lenses"]["CM"] == {"value": 0x100, "flc": True}


def test_keep_does_not_survive_an_exception():
    scope = _scope()
    with pytest.raises(ZeroDivisionError):
        with OpticsSession(scope) as optics:
            optics.nudge_lens("CM", 0x100)
            optics.keep()
            1 / 0
    assert not optics.restore_report.kept
    assert scope.get_optics_state()["lenses"]["CM"] == {"value": 0, "flc": False}


def test_moves_to_a_target_are_split_into_capped_writes():
    scope = _scope()
    with OpticsSession(scope) as optics:
        optics.move_lens("CM", 0x1000)
        writes = [c for c in scope.calls if c[0] == "set_lens_flc" and c[1]["name"] == "CM"]
        assert len(writes) == -(-0x1000 // STEP_CAPS["CM"])
        assert scope.get_optics_state()["lenses"]["CM"]["value"] == 0x1000


# --- FLC is global (F200, 2026-11-16) ---------------------------------------------


def test_the_mock_flc_is_one_register_shared_by_every_mode():
    """What the F200 showed for CM and CL3 on 2026-11-16."""
    scope = _scope("Alignment")
    assert scope.get_optics_state()["lenses"]["CL3"] == {"value": 0xB6C0, "flc": False}
    scope.set_lens_flc("CL3", 0xB6D0)
    scope.select_function_mode("MAG")
    assert scope.get_optics_state()["lenses"]["CL3"] == {"value": 0xB6D0, "flc": True}
    scope.release_lens_flc("CL3")  # released in MAG ...
    assert scope.get_optics_state()["lenses"]["CL3"] == {"value": 0xAC00, "flc": False}
    scope.select_function_mode("Alignment")  # ... released in ALIGN too
    assert scope.get_optics_state()["lenses"]["CL3"] == {"value": 0xB6C0, "flc": False}


def _kept_alignment():
    """The column as left on 2026-11-16: the alignment kept under FLC."""
    scope = _scope("Alignment")
    for name, value in {"CL1": 0x67C0, "CL2": 0x8515, "CL3": 0xA419, "CM": 0x4000}.items():
        scope.set_flc_for_test(name, value)
    return scope


def test_a_session_that_starts_under_flc_puts_the_flc_values_back():
    scope = _kept_alignment()
    start = scope.get_optics_state()
    scope.select_function_mode("MAG")
    mag_pla = scope.get_optics_state()["deflectors"]["PLA"]
    scope.select_function_mode("Alignment")
    with OpticsSession(scope) as optics:
        optics.nudge_lens("CM", 0x100)
        optics.nudge_deflector("CL_STIG", dx=0x20)
        optics.select_function_mode("MAG")
        optics.nudge_lens("CL3", -0x40)
        optics.nudge_deflector("PLA", dx=0x30)
    assert optics.restore_report.complete, optics.restore_report
    assert scope.get_function_mode()["index"] == 0
    assert scope.get_optics_state()["lenses"] == start["lenses"]
    assert scope.get_optics_state()["deflectors"] == start["deflectors"]
    scope.select_function_mode("MAG")
    mag = scope.get_optics_state()
    assert mag["lenses"]["CM"] == {"value": 0x4000, "flc": True}
    assert mag["lenses"]["CL3"] == {"value": 0xA419, "flc": True}
    assert mag["deflectors"]["PLA"] == mag_pla


def test_restore_writes_each_lens_once_and_never_replays_a_mid_run_value():
    """The old per-mode restore wrote MAG's baseline -- taken after this run had
    already moved CM in ALIGN -- before ALIGN's: a mid-run value briefly back on
    the column, and two writes to one register."""
    scope = _kept_alignment()
    with OpticsSession(scope) as optics:
        optics.nudge_lens("CM", 0x100)
        optics.select_function_mode("MAG")
        scope.calls.clear()
    writes = [kw for name, kw in scope.calls if name == "set_lens_flc"]
    assert writes == [{"name": "CM", "value": 0x4000}]


def test_olf_rocked_from_an_flc_reference_goes_back_to_that_value_not_the_preset():
    scope = _scope("Alignment")
    scope.set_flc_for_test("OLf", 0x7ECF)  # rocked by hand, left under FLC
    with OpticsSession(scope) as optics:
        with optics.olf_rocked(+0x40):
            assert scope.get_optics_state()["lenses"]["OLf"]["value"] == 0x7F0F
        assert scope.get_optics_state()["lenses"]["OLf"] == {"value": 0x7ECF, "flc": True}
    assert optics.restore_report.complete, optics.restore_report


def test_a_per_mode_deflector_left_wrong_in_another_mode_is_reported():
    """Read back in its own mode: the start mode alone cannot see it."""
    scope = _scope("Alignment")
    with pytest.warns(RuntimeWarning, match="NOT fully restored"):
        with OpticsSession(scope) as optics:
            optics.select_function_mode("MAG")
            optics.nudge_deflector("PLA", dx=0x30)
            scope.optics_drop_writes.add("PLA")
    assert any(k.startswith("deflector:PLA@") for k in optics.restore_report.mismatches)
