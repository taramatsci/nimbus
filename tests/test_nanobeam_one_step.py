"""The one-step nanobeam route (operator 2026-12-17, decided as the default 2026-12-18)."""

from __future__ import annotations

import json

import pytest

from nimbus.alignments.nanobeam.align import align_nanobeam
from nimbus.alignments.nanobeam.procedure import AlignmentEngine, one_step_procedure
from nimbus.alignments.optics_session import OpticsSession, OpticsStepError
from nimbus.microscopes.types import StagePosition
from tests.test_nanobeam_procedure import _loop_operator, _loop_scope

CL3 = 0xA500


def _reference(scope):
    return scope.get_optics_state()["lenses"]["OLf"]["value"]


def _on_sample(scope, z_um=36.27):
    scope._stage = StagePosition(x=0.0, y=0.0, z=z_um * 1e-6, alpha=0.0, beta=0.0)
    return scope


def _lens_writes(scope):
    return [(kw["name"], kw["value"]) for name, kw in scope.calls if name == "set_lens_flc"]


# --- the procedure as data ------------------------------------------------------------


def test_the_route_jumps_cm_and_cl3_then_trims_ba2_ba1_and_focuses_by_z():
    steps = one_step_procedure(cl3=CL3)
    names = [s.name for s in steps]
    assert names[:3] == ["start_state", "cm_jump", "cl3_typed"]
    assert [(s.kind, s.params) for s in steps[1:3]] == [
        ("jump_lens", {"lens": "CM", "value": 0x8000}),
        ("jump_lens", {"lens": "CL3", "value": CL3})]
    # No capped ramp and no intermediate CM: nothing else writes a lens.
    assert not [s for s in steps if s.kind == "set_lens"]
    # BA2 then BA1, twice, on the OLf-condensed spot (OLf held, not rocked).
    trims = [s.name for s in steps if s.kind in ("tilt", "centre")]
    assert trims == ["tilt", "centre", "tilt_2", "centre_2"]
    assert all(s.params == {"rock": 0} for s in steps if s.kind == "tilt")
    assert names.index("olf_condense") < names.index("tilt") < names.index("centre_2") \
        < names.index("olf_back") < names.index("ca_in") < names.index("aperture_check")
    # The CA comes out for the trim and goes back in (user 2026-12-18); PLA is not touched.
    assert [s.params["hole"] for s in steps if s.kind == "set_aperture"] == [0, "small"]
    assert not [s for s in steps if s.params.get("knob") == "PLA"]
    # Last: the sample is focused with Z in MAG, and the lens state it must keep is named.
    last = steps[-1]
    assert (last.name, last.kind, last.mode) == ("z_focus", "z_focus", "MAG")
    assert last.params["fixed"] == {"CM": 0x8000, "CL3": CL3}


def test_without_cl3_the_operator_focuses_with_cl3_and_the_passes_are_configurable():
    steps = one_step_procedure(final_cm=0x6000, passes=3)
    focus = next(s for s in steps if s.name == "cl3_focus")
    assert (focus.kind, focus.mode) == ("haadf_focus", "MAG")
    assert [s.name for s in steps if s.kind == "tilt"] == ["tilt", "tilt_2", "tilt_3"]
    assert steps[-1].params["fixed"] == {"CM": 0x6000}
    for bad in ({"final_cm": 0}, {"final_cm": 0x10000}, {"cl3": 0x10000}, {"passes": 0}):
        with pytest.raises(ValueError):
            one_step_procedure(**bad)


# --- the jump -------------------------------------------------------------------------


def test_the_jump_is_one_write_past_the_step_cap_and_only_for_cm_and_cl3():
    scope = _loop_scope()
    with OpticsSession(scope) as optics:
        optics.jump_lens("CM", 0x8000, why="test")
        assert optics.events[-1]["action"] == "jump_lens_flc"
        with pytest.raises(OpticsStepError, match="may not jump"):
            optics.jump_lens("CL1", 0x1000)
        with pytest.raises(OpticsStepError, match="may not jump"):
            optics.jump_lens("OLf", 0x9000)
        with pytest.raises(OpticsStepError, match="DAC range"):
            optics.jump_lens("CL3", 0x10000)
        # Every other write keeps its cap.
        with pytest.raises(OpticsStepError, match="over the cap"):
            optics.set_lens("CM", 0x0)
    # Restored like any FLC write: CM back off FLC.
    assert scope.get_optics_state()["lenses"]["CM"]["flc"] is False
    assert _lens_writes(scope) == [("CM", 0x8000)]


# --- the run, by hand ------------------------------------------------------------------


def test_by_hand_it_writes_cm_and_cl3_once_keeps_olf_fixed_and_records_z():
    scope = _on_sample(_loop_scope())
    reference = _reference(scope)
    prompts = []
    result = AlignmentEngine(scope, ask=_loop_operator(scope, prompts), small_cla_hole=2,
                             olf_max=reference + 0x1000).run(one_step_procedure(cl3=CL3))
    assert result.completed, result.reason
    assert _lens_writes(scope) == [("CM", 0x8000), ("CL3", CL3)]
    lenses = scope.get_optics_state()["lenses"]
    assert lenses["CM"] == {"value": 0x8000, "flc": True}
    assert lenses["CL3"] == {"value": CL3, "flc": True}
    assert lenses["OLf"] == {"value": reference, "flc": False}
    assert scope.aperture_moves == [("CLA", 0), ("CLA", 2)]
    assert scope.haadf_inserted is True
    jumped = [r for r in result.log.records if r.decision.endswith(" jumped")]
    assert [(r.reasoning["lens"], r.reasoning["after"]) for r in jumped] == [
        ("CM", hex(0x8000)), ("CL3", hex(CL3))]
    z = next(r for r in result.log.records if r.decision == "Z recorded")
    assert z.reasoning["stage_z_um"] == pytest.approx(36.27)
    assert z.reasoning["olf"] == hex(reference) and z.reasoning["lens_state_moved"] == {}
    assert any("stage height (Z) only" in p and "Do not touch OLf or CL3" in p for p in prompts)


def test_an_olf_refocus_during_the_z_focus_is_handed_back_until_olf_is_back():
    scope = _on_sample(_loop_scope())
    reference = _reference(scope)
    prompts = []
    inner = _loop_operator(scope, prompts)
    # Refocused by OLf first; put back when handed the step; then Z only.
    turns = iter([reference - 0x74, reference, reference])

    def ask(prompt):
        if "stage height (Z) only" in prompt or "lens state moved" in prompt:
            prompts.append(prompt)
            scope.set_lens_for_test("OLf", next(turns))
            return "done"
        return inner(prompt)

    result = AlignmentEngine(scope, ask=ask, small_cla_hole=2, olf_max=reference + 0x1000).run(
        one_step_procedure(cl3=CL3))
    assert result.completed, result.reason
    handed = [p for p in prompts if "lens state moved during the Z focus" in p]
    assert len(handed) == 1 and "OLf" in handed[0]
    zs = [r for r in result.log.records if r.decision == "Z recorded"]
    assert list(zs[0].reasoning["lens_state_moved"]) == ["OLf"]
    assert zs[-1].reasoning["lens_state_moved"] == {}


def test_an_unreadable_z_is_recorded_and_does_not_stop_the_alignment(tmp_path):
    scope = _loop_scope()

    def broken():
        raise RuntimeError("stage not readable")

    scope.get_stage_position = broken
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=_reference(scope) + 0x1000,
                       session_dir=tmp_path, cl3=CL3, small_cla_hole=2)
    assert a.completed, a.reason
    assert a.stage_z_um is None
    decisions = [r.decision for r in a.log.records]
    assert "Z not readable" in decisions and "Z not recorded" in decisions


def test_an_abort_puts_cm_and_cl3_back():
    scope = _loop_scope()
    before = scope.get_optics_state()["lenses"]

    def ask(prompt):
        if "Move to a nearby vacuum" in prompt:
            return "abort"
        if "Type 'restore'" in prompt or "restore" in prompt.lower():
            return "restore"
        return "done"

    result = AlignmentEngine(scope, ask=ask, small_cla_hole=2,
                             olf_max=_reference(scope) + 0x1000).run(one_step_procedure(cl3=CL3))
    assert not result.completed and result.stopped_at == "to_vacuum"
    after = scope.get_optics_state()["lenses"]
    assert after["CM"] == before["CM"] and after["CL3"] == before["CL3"]


# --- align_nanobeam ----------------------------------------------------------------------


def test_align_nanobeam_takes_the_one_step_route_by_default_and_says_so(tmp_path):
    scope = _on_sample(_loop_scope())
    reference = _reference(scope)
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=reference + 0x1000,
                       session_dir=tmp_path, cl3=CL3, small_cla_hole=2)
    assert a.completed, a.reason
    s = a.summary()
    assert (s["route"], s["cl3"], s["olf_reference"]) == ("one_step", hex(CL3), hex(reference))
    assert s["stage_z_um"] == pytest.approx(36.27) and s["final_cm"] == 0x8000
    saved = json.loads((tmp_path / "alignment_summary.json").read_text())
    assert saved["route"] == "one_step" and saved["stage_z_um"] == pytest.approx(36.27)
    assert _lens_writes(scope) == [("CM", 0x8000), ("CL3", CL3)]


def test_the_per_cm_loop_is_still_there_as_the_fallback(tmp_path):
    scope = _loop_scope()
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=_reference(scope) + 0x1000,
                       session_dir=tmp_path, route="per_cm", final_cm=0x4000, small_cla_hole=2)
    assert a.completed, a.reason
    assert (a.route, a.cl3, a.stage_z_um) == ("per_cm", None, None)
    assert {name for name, _ in _lens_writes(scope)} == {"CM"}     # the capped ramp


def test_align_nanobeam_checks_the_route_and_its_arguments(tmp_path):
    scope = _loop_scope()
    with pytest.raises(ValueError, match="route"):
        align_nanobeam(scope, ask=input, olf_max=0x9000, session_dir=tmp_path, route="ramp")
    with pytest.raises(ValueError, match="cl3"):
        align_nanobeam(scope, ask=input, olf_max=0x9000, session_dir=tmp_path,
                       route="per_cm", cl3=CL3)


def test_the_simulated_column_takes_the_one_step_route(tmp_path):
    from nimbus.alignments.nanobeam.simulated import simulated_column

    col = simulated_column(say=None)
    a = align_nanobeam(col.microscope, ask=col.ask, olf_max=col.olf_max, session_dir=tmp_path,
                       cl3=CL3, small_cla_hole=col.small_cla_hole)
    assert a.completed, a.reason
    assert a.route == "one_step"
