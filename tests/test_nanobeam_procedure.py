"""The nanobeam alignment as data, run by the engine on the simulated column."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from nimbus.microscopes.mock import MockMicroscope
from nimbus.processing.probe_metrics import locate_spot
from nimbus.alignments.decision_records import DecisionLog
from nimbus.alignments.nanobeam.procedure import (
    AlignmentEngine,
    StepSpec,
    nanobeam_procedure,
)
from nimbus.alignments.nanobeam.observers import CameraObserver


def _misaligned():
    scope = MockMicroscope()
    scope.select_function_mode("Alignment")
    scope.set_deflector("BA1", 0x7800 + 0x200, 0x7EE0 - 0x180)
    scope.set_deflector("BA2", 0x6A90 + 0x180, 0x854C)
    return scope


def _operator(scope, prompts, replies=None):
    """Says 'done'; puts the small aperture in off-centre and centres it when asked."""
    def ask(prompt):
        prompts.append(prompt)
        if replies:
            return replies.pop(0)
        if "smallest condenser aperture" in prompt:
            scope.beam_model.aperture_offset = (6.0, -4.0)
        if "centre the condenser aperture" in prompt:
            scope.beam_model.aperture_offset = (0.0, 0.0)
        return "done"
    return ask


def _with_apertures(scope, fail=False):
    """Motorised apertures on a mock that has none (the CLA starts on hole 2)."""
    scope.aperture_holes = {"CLA": 2, "OLA": 0}
    scope.aperture_moves = []

    def set_aperture_hole(aperture, hole):
        if fail:
            raise RuntimeError("aperture CLA read hole 2 20.0 s after being set to 0")
        before = scope.aperture_holes[aperture]
        scope.aperture_holes[aperture] = hole
        scope.aperture_moves.append((aperture, hole))
        return {"aperture": aperture, "hole": hole, "open": hole == 0,
                "hole_before": before, "seconds": 3.1}

    scope.set_aperture_hole = set_aperture_hole
    scope.get_aperture = lambda aperture: {"aperture": aperture,
                                           "hole": scope.aperture_holes[aperture],
                                           "open": scope.aperture_holes[aperture] == 0}
    return scope


def _with_haadf(scope, inserted=True, fail=False):
    """A HAADF the server can retract (the mock has none); its moves are recorded."""
    scope.haadf = {"inserted": inserted, "retracts": 0}

    def retract_detector():
        if fail:
            raise RuntimeError("Select Detector is not Active!")
        scope.haadf["retracts"] += 1
        scope.haadf["inserted"] = False
        return False

    scope.retract_detector = retract_detector
    scope.get_detector_inserted = lambda: scope.haadf["inserted"]
    return scope


def _camera(scope):
    return CameraObserver(scope, exposure_s={"probe": 0.02, "disc": 0.2})


# --- the procedure as data --------------------------------------------------------


def test_the_procedure_follows_the_sop_and_unrolls_the_cm_ramp():
    steps = nanobeam_procedure(target_cm=0x3000)
    names = [s.name for s in steps]
    assert names[0] == "align_start"
    assert [n for n in names if n.endswith("_raise")] == ["cm_1000_raise", "cm_2000_raise", "cm_3000_raise"]
    assert names.index("copy_to_mag") < names.index("round_trip") < names.index("aperture_check")
    assert not any(n.endswith("_stig") for n in names)
    assert any(n.endswith("_stig") for n in (s.name for s in nanobeam_procedure(target_cm=0x7000)))


def test_probe_size_and_aperture_out_come_before_the_centring_and_tilt():
    """Operator, 2026-11-26: SOP 6.3 belongs at the start, before 6.2."""
    names = [s.name for s in nanobeam_procedure(target_cm=0x2000)]
    assert names[:7] == ["align_start", "haadf_out", "spot1_df_out", "ca_out", "centre_dot",
                         "tilt", "centre_after_tilt"]
    assert "centre_spot1" not in names


def test_the_ramp_ends_at_the_target_even_off_the_step():
    names = [s.name for s in nanobeam_procedure(target_cm=0x4800)]
    assert [n for n in names if n.endswith("_raise")] == [
        "cm_1000_raise", "cm_2000_raise", "cm_3000_raise", "cm_4000_raise", "cm_4800_raise"]
    with pytest.raises(ValueError):
        nanobeam_procedure(target_cm=0)


def test_the_target_gets_the_refinement_pass_and_only_the_target():
    """focus -> centre -> tilt -> condense a little more -> centre, at the target CM."""
    steps = nanobeam_procedure(target_cm=0x5000)
    names = [s.name for s in steps]
    block = names[names.index("cm_5000_raise"):names.index("copy_to_mag")]
    assert block == ["cm_5000_raise", "cm_5000_focus", "cm_5000_centre", "cm_5000_tilt",
                     "cm_5000_condense", "cm_5000_recentre"]
    assert [n for n in names if n.endswith("_condense")] == ["cm_5000_condense"]
    assert {s.sop for s in steps if s.name.startswith("cm_5000_") and s.kind != "set_lens"} == {"6.4 refine"}


def test_the_aperture_check_is_after_the_small_aperture_and_rocks_olf():
    names = [s.name for s in nanobeam_procedure(target_cm=0x2000)]
    assert names.index("insert_small_ca") < names.index("aperture_check")
    scope = _misaligned()
    prompts = []
    AlignmentEngine(scope, ask=_operator(scope, prompts), camera=None).run(
        [StepSpec("aperture_check", "6.6", "aperture", "Alignment")])
    assert "Rock OLf" in prompts[0] and "condenser aperture" in prompts[0]


def test_operator_steps_need_an_instruction_and_kinds_are_checked():
    with pytest.raises(ValueError):
        StepSpec("x", "6.3", "operator")
    with pytest.raises(ValueError):
        StepSpec("x", "6.3", "teleport")


# --- with the camera ----------------------------------------------------------------


def test_the_full_alignment_completes_and_is_kept():
    scope = _with_haadf(_with_apertures(_misaligned()))
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts), camera=_camera(scope)).run(
        nanobeam_procedure(target_cm=0x4000))
    assert result.completed, result.reason
    assert result.restore_report.kept
    state = scope.get_optics_state()
    assert state["lenses"]["CM"] == {"value": 0x4000, "flc": True}
    probe = locate_spot(scope.acquire_beam_image(0.02)["image"])
    assert abs(probe.x - 127.5) < 1 and abs(probe.y - 127.5) < 1
    # The operator was asked only for what nimbus cannot do: the three
    # operator steps, the aperture, and the condense at the target (no
    # controller yet).
    assert len(prompts) == 5
    assert any("centre the condenser aperture" in p for p in prompts)
    assert any("Condense a little more" in p for p in prompts)
    deciders = Counter(r.decided_by for r in result.log.records)
    assert deciders["controller"] > 0 and deciders["operator"] == 5
    # MAG holds the condenser copied from ALIGN.
    scope.select_function_mode("MAG")
    mag = scope.get_optics_state()["lenses"]
    assert mag["CM"]["value"] == 0x4000 and mag["CL1"]["value"] == 0xE000


def test_an_abort_restores_the_column():
    scope = _misaligned()
    start = scope.get_optics_state()
    replies = ["done", "done", "abort"]
    result = AlignmentEngine(scope, ask=_operator(scope, [], replies), camera=_camera(scope)).run(
        nanobeam_procedure(target_cm=0x2000))
    assert not result.completed
    assert result.reason == "aborted by the operator"
    assert result.restore_report.complete and not result.restore_report.kept
    end = scope.get_optics_state()
    assert end["lenses"] == start["lenses"]
    assert end["deflectors"] == start["deflectors"]


def test_a_step_that_keeps_failing_stops_the_run_and_restores():
    scope = _misaligned()
    scope.beam_model.aperture_offset = (6.0, -4.0)

    def stubborn(prompt):  # never actually centres the aperture
        return "done"

    procedure = [StepSpec("aperture_check", "6.6", "aperture", "Alignment", max_attempts=2)]
    result = AlignmentEngine(scope, ask=stubborn, camera=_camera(scope)).run(procedure)
    assert not result.completed
    assert result.stopped_at == "aperture_check"
    assert "failed 2 times" in result.reason


def test_a_failed_round_trip_goes_back_to_the_copy():
    scope = _misaligned()
    procedure = [
        StepSpec("copy_to_mag", "6.5", "copy_to_mag", "Alignment"),
        StepSpec("round_trip", "6.5", "round_trip", None, on_fail="copy_to_mag"),
    ]
    engine = AlignmentEngine(scope, ask=lambda p: "done", camera=_camera(scope))
    original = engine._round_trip
    calls = []

    def flaky(optics, spec):
        calls.append(1)
        return ("failed", "simulated disagreement") if len(calls) == 1 else original(optics, spec)

    engine._round_trip = flaky
    result = engine.run(procedure)
    assert result.completed
    assert any(r.decision == "go back to copy_to_mag" for r in result.log.records)


def test_the_loop_guard_ends_a_procedure_that_cannot_make_progress():
    scope = _misaligned()
    procedure = [StepSpec("round_trip", "6.5", "round_trip", None,
                          on_fail="round_trip", max_attempts=100)]
    result = AlignmentEngine(scope, ask=lambda p: "done", camera=_camera(scope),
                             loop_factor=5).run(procedure)
    assert not result.completed
    assert "loop guard" in result.reason


# --- without a camera: the real column today ------------------------------------------


def test_without_a_camera_the_operator_does_the_judged_steps_and_nimbus_the_writes():
    scope = _misaligned()
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts), camera=None).run(
        nanobeam_procedure(target_cm=0x2000))
    assert result.completed
    # nimbus made the deterministic writes: the CM ramp and the copy to MAG.
    assert scope.get_optics_state()["lenses"]["CM"]["value"] == 0x2000
    scope.select_function_mode("MAG")
    assert scope.get_optics_state()["lenses"]["CM"]["value"] == 0x2000
    # Every judged step was asked of the operator, and recorded as theirs.
    assert any("Beam Align 1" in p for p in prompts)
    assert any("Beam Align 2" in p for p in prompts)
    assert any("CL3 (not OLf)" in p for p in prompts)
    assert any("PLA" in p for p in prompts)
    operator = [r for r in result.log.records if r.decided_by == "operator"]
    assert len(operator) == len(prompts)
    assert all(r.state_before is not None and r.state_after is not None for r in operator)


def test_the_log_writes_and_reads_back_as_json_lines(tmp_path):
    scope = _misaligned()
    result = AlignmentEngine(scope, ask=_operator(scope, []), camera=_camera(scope)).run(
        nanobeam_procedure(target_cm=0x1000))
    path = result.log.write_jsonl(tmp_path / "decisions.jsonl")
    rows = DecisionLog.read_jsonl(path)
    assert len(rows) == len(result.log.records)
    assert {"step", "decided_by", "decision", "observation", "action"} <= set(rows[0])



def test_abort_on_an_operator_step_stops_at_once_and_is_not_re_asked():
    scope = _misaligned()
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts, ["abort"]),
                             camera=_camera(scope)).run(nanobeam_procedure(target_cm=0x1000))
    assert not result.completed and result.stopped_at == "align_start"
    sop = [p for p in prompts if p.startswith("[SOP")]
    assert len(sop) == 1
    # Then only the restore-or-keep question; an unclear answer restores.
    assert all("'restore'" in p for p in prompts if not p.startswith("[SOP"))
    assert any(r.decision == "column restored" for r in result.log.records)


def test_after_an_abort_the_operator_can_keep_the_column_as_it_is():
    """F200 2026-12-07: BA2 aligned by hand, then an abort put it back."""
    scope = _misaligned()
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        if prompt.startswith("[SOP 6.2] Stop the scan"):
            scope.set_deflector("BA2", 0x6A90 + 0x40, 0x854C)   # the operator's hand
            return "done"
        if "'restore'" in prompt:
            return "keep"
        return "abort"

    result = AlignmentEngine(scope, ask=ask, camera=_camera(scope)).run(
        nanobeam_procedure(target_cm=0x1000))
    assert not result.completed
    stop = next(p for p in prompts if "'restore'" in p)
    assert "BA2" in stop                     # what changed is shown
    assert scope.get_optics_state()["deflectors"]["BA2"] == [0x6A90 + 0x40, 0x854C]
    assert any(r.decision == "column kept as it is" for r in result.log.records)


def test_after_an_abort_restore_puts_the_column_back():
    scope = _misaligned()

    def ask(prompt):
        if prompt.startswith("[SOP 6.2] Stop the scan"):
            scope.set_deflector("BA1", 0x7800, 0x7EE0)
            return "done"
        return "restore" if "'restore'" in prompt else "abort"

    result = AlignmentEngine(scope, ask=ask, camera=_camera(scope)).run(
        nanobeam_procedure(target_cm=0x1000))
    assert not result.completed and result.restore_report is not None
    assert any(r.decision == "column restored" for r in result.log.records)


def test_copy_to_mag_pins_in_align_and_writes_nothing_in_mag():
    """FLC is global (F200, 2026-11-16): CL3/CM moved through FLC are already in
    MAG; CL1/CL2 still on their presets are pinned at their ALIGN value -- a
    zero-size write -- so MAG needs no writes at all. The old step moved them
    in MAG in capped writes from MAG's own preset: ~3 minutes on the column."""
    scope = _misaligned()
    scope.set_lens_flc("CL3", 0xA119)
    scope.set_lens_flc("CM", 0x4000)
    procedure = [
        StepSpec("copy_to_mag", "6.5", "copy_to_mag", "Alignment"),
        StepSpec("round_trip", "6.5", "round_trip", None),
    ]
    align = scope.get_optics_state()["lenses"]
    engine = AlignmentEngine(scope, ask=lambda p: "done", camera=_camera(scope))
    scope.calls.clear()
    result = engine.run(procedure)
    assert result.completed, result.reason
    writes = [kw["name"] for name, kw in scope.calls if name == "set_lens_flc"]
    assert writes == ["CL1", "CL2"]  # the pins, in ALIGN
    scope.select_function_mode("MAG")
    mag = scope.get_optics_state()["lenses"]
    for name in ("CL1", "CL2", "CL3", "CM"):
        assert mag[name] == {"value": align[name]["value"], "flc": True}
    copy = next(r for r in result.log.records if r.step == "copy_to_mag" and r.decided_by == "engine"
                and r.decision != "step done")
    assert copy.decision == "condenser already shared with MAG"


# --- per-step observers ---------------------------------------------------------------


def test_the_camera_judges_only_the_kinds_it_is_given():
    scope = _misaligned()
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts), camera=_camera(scope),
                             camera_for={"centre"}).run(nanobeam_procedure(target_cm=0x1000))
    assert result.completed, result.reason
    assert not any("Beam Align 1" in p for p in prompts)       # centring: the camera's
    assert any("Beam Align 2" in p for p in prompts)           # tilt: by hand
    assert any("CL3 (not OLf)" in p for p in prompts)          # focus: by hand
    start = result.log.records[0]
    assert start.reasoning["judged_by"]["centre_dot"] == "camera"
    assert start.reasoning["judged_by"]["tilt"] == "operator"
    assert start.reasoning["judged_by"]["cm_1000_condense"] == "operator"
    done = {r.step: r.reasoning.get("judged_by") for r in result.log.records
            if r.decision == "step done"}
    assert done["centre_dot"] == "camera" and done["tilt"] == "operator"
    assert done["align_start"] is None


def test_a_step_name_can_hand_one_step_to_the_camera():
    scope = _misaligned()
    engine = AlignmentEngine(scope, ask=lambda p: "done", camera=_camera(scope),
                             camera_for={"centre_dot"})
    procedure = nanobeam_procedure(target_cm=0x1000)
    by = {s.name: engine.judged_by(s) for s in procedure}
    assert by["centre_dot"] == "camera" and by["centre_after_tilt"] == "operator"


def test_camera_for_refuses_what_the_camera_cannot_judge():
    scope = _misaligned()
    for bad in ({"condense"}, {"teleport"}, {"cm_1000_condense"}):
        engine = AlignmentEngine(scope, ask=lambda p: "done", camera=_camera(scope), camera_for=bad)
        with pytest.raises(ValueError):
            engine.run(nanobeam_procedure(target_cm=0x1000))
    with pytest.raises(ValueError):
        AlignmentEngine(scope, ask=lambda p: "done", supervise="sometimes")


def test_without_a_camera_camera_for_changes_nothing():
    scope = _misaligned()
    engine = AlignmentEngine(scope, ask=lambda p: "done", camera=None, camera_for={"centre"})
    assert all(engine.judged_by(s) == "operator" for s in nanobeam_procedure(target_cm=0x1000))


# --- supervision -------------------------------------------------------------------------


def _supervisor(scope, prompts, go="go", apply="y", keep="y"):
    base = _operator(scope, prompts)

    def ask(prompt):
        if "Type 'go'" in prompt:
            prompts.append(prompt)
            return go(prompt) if callable(go) else go
        if "Apply?" in prompt:
            prompts.append(prompt)
            return apply(prompt) if callable(apply) else apply
        if "Keep it?" in prompt or "Accept?" in prompt:
            prompts.append(prompt)
            return keep(prompt) if callable(keep) else keep
        return base(prompt)
    return ask


def test_supervised_moves_are_proposed_recorded_and_the_run_completes():
    scope = _misaligned()
    prompts = []
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                             supervise="move").run(nanobeam_procedure(target_cm=0x1000))
    assert result.completed, result.reason
    assert any("propose knob BA1" in p for p in prompts)
    assert any("propose knob BA2" in p for p in prompts)
    assert any("propose knob CL3" in p for p in prompts)
    approvals = [r for r in result.log.records if r.decision == "correction approved"]
    assert approvals and all(r.decided_by == "operator" and r.action for r in approvals)
    assert any(r.decision == "camera step approved" for r in result.log.records)


def test_step_supervision_asks_before_each_camera_step_but_not_each_move():
    scope = _misaligned()
    prompts = []
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                             supervise="step").run(nanobeam_procedure(target_cm=0x1000))
    assert result.completed, result.reason
    assert any("Type 'go'" in p for p in prompts)
    assert not any("Apply?" in p for p in prompts)


def test_the_operator_can_take_a_camera_step_by_hand():
    scope = _misaligned()
    prompts = []
    go = lambda p: "hand" if p.startswith("[SOP 6.2] tilt:") else "go"
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts, go=go), camera=_camera(scope),
                             supervise="step").run(nanobeam_procedure(target_cm=0x1000))
    assert result.completed, result.reason
    assert any("Beam Align 2" in p for p in prompts)
    tilt = next(r for r in result.log.records if r.step == "tilt" and r.decision == "step done")
    assert tilt.reasoning["judged_by"] == "operator"
    assert any(r.step == "tilt" and r.decision == "taken by hand" for r in result.log.records)


def test_a_declined_correction_hands_the_step_over_and_it_re_measures():
    scope = _misaligned()
    prompts = []
    answers = iter(["n"])
    apply = lambda p: next(answers, "y")
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts, apply=apply),
                             camera=_camera(scope), supervise="move").run(procedure)
    assert result.completed, result.reason
    assert any("declined the BA1 correction" in p for p in prompts)
    decisions = [r.decision for r in result.log.records if r.decided_by == "operator"]
    assert "correction declined" in decisions and "fixed, retry" in decisions


def test_abort_during_a_supervised_correction_restores_the_column():
    scope = _misaligned()
    start = scope.get_optics_state()
    result = AlignmentEngine(scope, ask=_supervisor(scope, [], apply="abort"),
                             camera=_camera(scope), supervise="move").run(
        nanobeam_procedure(target_cm=0x1000))
    assert not result.completed and result.reason == "aborted by the operator"
    assert result.restore_report.complete and not result.restore_report.kept
    end = scope.get_optics_state()
    assert end["lenses"] == start["lenses"] and end["deflectors"] == start["deflectors"]


# --- the clipping Screen Camera -------------------------------------------------------


def test_the_whole_alignment_runs_on_a_12_bit_camera_that_clips_the_focused_probe():
    """The F200 condition (n02, 2026-11-20/26): every focus is a V-curve on
    unclipped frames, and the stigmation at CM 7000 is judged off focus at the
    distance the preceding focus fit gives."""
    scope = _misaligned()
    scope.beam_model.full_scale = 4095
    scope.beam_model.flux_per_s = 4.0e8
    camera = CameraObserver(scope, exposure_s={"probe": 0.001, "disc": 0.002})
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts), camera=camera).run(
        nanobeam_procedure(target_cm=0x7000))
    assert result.completed, result.reason
    scans = [r for r in result.log.records if r.decision == "V-curve scan"]
    assert any(r.reasoning["rejected"]["size not trusted"] > 0 for r in scans)
    stig = next(r for r in result.log.records
                if r.step == "cm_7000_stig" and r.decision in ("measured the CL stig response",
                                                               "already round"))
    assert stig.reasoning["defocus"] != 0x400        # from the focus fit, not the default
    truth = scope.beam_model.truth(scope.get_optics_state())
    assert truth["astigmatism"] < 1.0 and abs(truth["defocus"]) < 0.25


# --- a camera frame that fails mid-step (F200, 2026-12-04) ------------------------------


class _FlakyCamera(CameraObserver):
    """Raises the F200's in-band refusal on the frames numbered in ``fail_on`` (1-based)."""

    def __init__(self, scope, fail_on):
        super().__init__(scope, exposure_s={"probe": 0.02, "disc": 0.2})
        self.fail_on = set(fail_on)
        self.frames = 0

    def observe(self, quantity):
        self.frames += 1
        if self.frames in self.fail_on:
            raise RuntimeError("acquire_beam_image failed on the microscope server: "
                               "'Select Detector is not Active!'")
        return super().observe(quantity)


def _answers(scope, prompts, on_failure):
    """'done' to everything; ``on_failure`` (popped in order) when the camera fails."""
    inner = _operator(scope, prompts)

    def ask(prompt):
        if "the Screen Camera failed" in prompt:
            prompts.append(prompt)
            return on_failure.pop(0)
        return inner(prompt)
    return ask


def test_a_camera_failure_hands_the_step_to_the_operator_and_the_run_is_kept():
    """Before this, one refused frame at CM 4000 restored the whole column."""
    scope = _misaligned()
    prompts = []
    camera = _FlakyCamera(scope, fail_on={12})
    result = AlignmentEngine(scope, ask=_answers(scope, prompts, ["hand"]), camera=camera).run(
        nanobeam_procedure(target_cm=0x4000))
    assert result.completed, result.reason
    assert result.restore_report.kept
    failed = [p for p in prompts if "the Screen Camera failed" in p]
    assert len(failed) == 1 and "Select Detector is not Active!" in failed[0]
    decisions = [r.decision for r in result.log.records]
    assert "camera failed" in decisions
    assert "taken by hand after a camera failure" in decisions
    by_hand = [r for r in result.log.records if r.decision == "step done"
               and r.reasoning.get("judged_by") == "operator"
               and r.step not in ("align_start", "spot1_ca_out")]
    assert by_hand, "the failed step is recorded as judged by the operator"


def test_a_measuring_nudge_is_undone_when_its_frame_fails():
    scope = _misaligned()
    start = scope.get_optics_state()["deflectors"]["BA1"]
    prompts = []
    # Frame 1 locates the probe; frame 2 is the first response nudge's.
    camera = _FlakyCamera(scope, fail_on={2})
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_answers(scope, prompts, ["hand"]), camera=camera).run(
        procedure)
    assert result.completed, result.reason
    assert "Moved by this step and kept: nothing." in prompts[0]
    assert tuple(scope.get_optics_state()["deflectors"]["BA1"]) == tuple(start)


def test_a_failed_step_lists_the_corrections_it_keeps():
    scope = _misaligned()
    prompts = []
    # 1 locate, 2-3 response nudges, 4 after the first correction: fails.
    camera = _FlakyCamera(scope, fail_on={4})
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    AlignmentEngine(scope, ask=_answers(scope, prompts, ["hand"]), camera=camera).run(procedure)
    assert "Moved by this step and kept: BA1 " in prompts[0]


def test_retry_runs_the_camera_step_again_without_using_an_attempt():
    scope = _misaligned()
    prompts = []
    camera = _FlakyCamera(scope, fail_on={1, 2})
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment", max_attempts=1)]
    result = AlignmentEngine(scope, ask=_answers(scope, prompts, ["retry", "retry"]),
                             camera=camera).run(procedure)
    assert result.completed, result.reason
    assert len(prompts) == 2
    done = [r for r in result.log.records if r.decision == "step done"]
    assert done[0].reasoning["judged_by"] == "camera"


def test_abort_after_a_camera_failure_restores_the_column():
    scope = _misaligned()
    start = scope.get_optics_state()
    camera = _FlakyCamera(scope, fail_on={4})
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_answers(scope, [], ["abort"]), camera=camera).run(
        procedure)
    assert not result.completed and result.reason == "aborted by the operator"
    assert scope.get_optics_state()["deflectors"] == start["deflectors"]


def test_a_failed_write_still_ends_the_run_and_restores():
    """Only a failed frame goes to the operator; a refused write is not a camera problem."""
    scope = _misaligned()
    start = scope.get_optics_state()
    real = scope.set_deflector
    calls = {"n": 0}

    def failing_set(name, x, y):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("EOS3 refused the write")
        return real(name, x, y)

    scope.set_deflector = failing_set
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    with pytest.raises(RuntimeError, match="EOS3 refused"):
        AlignmentEngine(scope, ask=lambda p: "done", camera=_camera(scope)).run(procedure)
    scope.set_deflector = real
    assert scope.get_optics_state()["deflectors"] == start["deflectors"]


# --- the operator sets the move limit and checks each result (F200, 2026-12-04) ---------


def test_limit_changes_the_knobs_largest_move_and_the_correction_is_proposed_again():
    scope = _misaligned()
    prompts = []
    answers = iter(["limit 100"])
    apply = lambda p: next(answers, "y")
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts, apply=apply),
                             camera=_camera(scope), supervise="move").run(procedure)
    assert result.completed, result.reason
    applies = [p for p in prompts if "Apply?" in p]
    assert "'limit <counts>' (largest BA1 move; now 1152" in applies[0]
    assert "limit 100" in applies[1] and "now 100," in applies[1]
    changed = next(r for r in result.log.records if r.decision == "BA1 move limit changed")
    assert changed.action == {"knob": "BA1", "limit_before": 1152, "limit": 100}
    moves = [r.action["delta"] for r in result.log.records if r.decision == "correct BA1"]
    assert moves and all(abs(d) <= 100 for move in moves for d in move)


def test_a_limit_above_the_ceiling_is_refused_and_asked_again():
    scope = _misaligned()
    prompts = []
    answers = iter(["limit 0x9999", "limit 0x200"])
    apply = lambda p: next(answers, "y")
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts, apply=apply),
                             camera=_camera(scope), supervise="move").run(procedure)
    assert result.completed, result.reason
    assert any(p.startswith("  not a BA1 limit: give 1 to 11520 counts") for p in prompts)
    limits = [r.action["limit"] for r in result.log.records
              if r.decision == "BA1 move limit changed"]
    assert limits == [0x200]


def test_each_written_correction_is_shown_and_kept_only_if_the_operator_says_so():
    scope = _misaligned()
    prompts = []
    keeps = iter(["n"])
    keep = lambda p: next(keeps, "y")
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    engine = AlignmentEngine(scope, ask=_supervisor(scope, prompts, keep=keep),
                             camera=_camera(scope), supervise="move")
    result = engine.run(procedure)
    assert result.completed, result.reason
    kept = [p for p in prompts if "Keep it?" in p]
    assert "offset_px_before" in kept[0] and "expected_offset_px" in kept[0]
    assert "offset_px_now" in kept[0]
    assert any("did not keep the BA1 correction" in p for p in prompts)
    decisions = [r.decision for r in result.log.records]
    assert "correction not kept" in decisions and "correction kept" in decisions
    undo = [r for r in result.log.records if r.decision.startswith("hand over: the operator "
                                                                   "did not keep")]
    assert undo


def test_a_correction_not_kept_is_put_back():
    scope = _misaligned()
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment", max_attempts=1)]
    before = {}

    def apply(prompt):
        before["BA1"] = tuple(scope.get_optics_state()["deflectors"]["BA1"])
        return "y"

    result = AlignmentEngine(scope, ask=_supervisor(scope, [], apply=apply, keep="n"),
                             camera=_camera(scope), supervise="move").run(procedure)
    assert not result.completed       # one attempt, handed over: the run stops
    # The engine restores the column at the end anyway; what matters is the
    # put-back itself: the hand-over is logged after it, with BA1 where it was
    # when the correction was proposed.
    handover = next(r for r in result.log.records
                    if r.decision.startswith("hand over: the operator did not keep"))
    assert tuple(handover.state_before["deflectors"]["BA1"]) == before["BA1"]


def test_step_supervision_neither_offers_a_limit_nor_asks_to_keep():
    scope = _misaligned()
    prompts = []
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                             supervise="step").run(nanobeam_procedure(target_cm=0x1000))
    assert result.completed, result.reason
    assert not any("Keep it?" in p or "limit <counts>" in p for p in prompts)


def test_the_keep_prompt_shows_the_saved_frame_with_its_markers(tmp_path):
    from PIL import Image

    scope = _misaligned()
    prompts = []
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                             supervise="move", frames_dir=tmp_path / "frames").run(procedure)
    assert result.completed, result.reason
    keep = next(p for p in prompts if "Keep it?" in p)
    assert "The correction is ON the column now" in keep
    first = tmp_path / "frames" / "001_centre_dot.png"
    assert str(first) in keep
    picture = np.asarray(Image.open(first).convert("RGB"))
    assert min(picture.shape[:2]) >= 512
    green = (picture[..., 1] > 200) & (picture[..., 0] < 50) & (picture[..., 2] < 50)
    red = (picture[..., 0] > 240) & (picture[..., 1] < 60) & (picture[..., 2] < 60)
    yellow = (picture[..., 0] > 230) & (picture[..., 1] > 190) & (picture[..., 2] < 30)
    assert green.any() and red.any() and yellow.any()
    kept = next(r for r in result.log.records if r.decision == "correction kept")
    assert kept.reasoning["frame"] == "001_centre_dot.png"
    # The raw counts beside the picture (F200, 2026-12-07: the PNG is stretched).
    raw = np.load(tmp_path / "frames" / "001_centre_dot.npy")
    assert raw.dtype == np.uint16 and raw.shape == (256, 256)


def test_the_tilt_frame_marks_the_halo_centre_and_the_spot(tmp_path):
    scope = _misaligned()
    scope.set_deflector("BA2", 0x6A90 + 0x400, 0x854C)
    prompts = []
    procedure = [StepSpec("tilt", "6.2", "tilt", "Alignment")]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                             supervise="move", frames_dir=tmp_path / "frames").run(procedure)
    assert result.completed, result.reason
    keep = next(p for p in prompts if "Keep it?" in p)
    assert "green +: the halo centre, red o: the bright spot" in keep
    assert "spot_from_halo_centre_px_now" in keep and "olf_side +0x300" in keep
    judged = next(r for r in result.log.records if r.decision.startswith("halo judged at OLf"))
    assert set(judged.reasoning["sides"]) == {"+0x0", "+0x300", "-0x300"}
    # All three sides are saved, picture and raw counts, before the first proposal.
    names = sorted(f.name for f in (tmp_path / "frames").iterdir())
    assert names[:6] == ["001_tilt.npy", "001_tilt.png", "002_tilt.npy", "002_tilt.png",
                         "003_tilt.npy", "003_tilt.png"]


def test_without_a_frames_dir_the_keep_prompt_has_only_the_numbers():
    scope = _misaligned()
    prompts = []
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                    supervise="move").run(procedure)
    keep = next(p for p in prompts if "Keep it?" in p)
    assert "The frame nimbus judged" not in keep


def test_a_frame_that_cannot_be_written_does_not_stop_the_alignment(tmp_path):
    scope = _misaligned()
    blocker = tmp_path / "frames"
    blocker.write_text("a file where the directory should be")
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    result = AlignmentEngine(scope, ask=_supervisor(scope, []), camera=_camera(scope),
                             supervise="move", frames_dir=blocker).run(procedure)
    assert result.completed, result.reason
    assert any(r.decision.startswith("check frame not written") for r in result.log.records)


# --- the OLf rock is the operator's (F200 2026-12-04: 0x300 too small to see the shadow) ---


def _olf_offsets(scope):
    """Record each OLf write as its distance from the first value OLf had."""
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    offsets = []
    real = scope.set_lens_flc

    def set_lens_flc(name, value):
        if name == "OLf":
            offsets.append(int(value) - reference)
        return real(name, value)

    scope.set_lens_flc = set_lens_flc
    return offsets


def _tilt_free():
    scope = MockMicroscope()
    scope.select_function_mode("Alignment")
    x, y = scope.beam_model.tilt_free_ba2(scope.get_optics_state())
    scope.set_deflector("BA2", int(round(x)), int(round(y)))
    return scope


def test_the_engine_rocks_olf_by_the_rock_it_is_given():
    from nimbus.alignments.optics_session import DEFAULT_OLF_ROCK

    scope = _misaligned()
    offsets = _olf_offsets(scope)
    procedure = [StepSpec("tilt", "6.2", "tilt", "Alignment")]
    result = AlignmentEngine(scope, ask=_operator(scope, []), camera=_camera(scope),
                             olf_rock=0x480).run(procedure)
    assert result.completed, result.reason
    assert max(abs(o) for o in offsets) == 0x480 > DEFAULT_OLF_ROCK
    start = next(r for r in result.log.records if r.decision == "run started")
    assert start.reasoning["olf_rock"] == 0x480


def test_the_operators_maximum_olf_bounds_the_rock_not_a_fixed_ceiling():
    """2026-12-11: no fixed OLf limit; the operator gives the maximum OLf value."""
    from nimbus.alignments.optics_session import OpticsSession, OpticsStepError

    scope = _misaligned()
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    with OpticsSession(scope, olf_rock=0x3000, olf_max=reference + 0x3000) as optics:
        with optics.olf_rocked(+0x3000):            # past the old 0x2000 ceiling
            pass
        with pytest.raises(OpticsStepError, match="above the maximum OLf"):
            optics.set_lens("OLf", reference + 0x3001)


def test_rock_at_the_go_prompt_sets_it_before_the_step_measures():
    scope = _misaligned()
    offsets = _olf_offsets(scope)
    prompts = []
    gos = iter(["rock 0x2001", "rock 0x400", "go"])
    procedure = [StepSpec("tilt", "6.2", "tilt", "Alignment")]
    olf_max = scope.get_optics_state()["lenses"]["OLf"]["value"] + 0x2000
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts, go=lambda p: next(gos)),
                             camera=_camera(scope), supervise="step",
                             olf_max=olf_max).run(procedure)
    assert result.completed, result.reason
    go_prompts = [p for p in prompts if "Type 'go'" in p]
    assert "OLf 0 and ±0x300" in go_prompts[0] and "rock <counts>" in go_prompts[0]
    assert "above the maximum OLf" in go_prompts[1]      # 0x2001 is past the operator's max
    assert f"OLf at most {olf_max:#06x}" in go_prompts[0]
    assert "OLf 0 and ±0x400" in go_prompts[2]
    assert max(abs(o) for o in offsets) == 0x400
    changed = [r for r in result.log.records if r.decision == "OLf rock changed"]
    assert [c.action for c in changed] == [{"rock_before": 0x300, "rock": 0x400}]


def test_no_tilt_is_put_to_the_operator_who_can_rock_wider_and_measure_again():
    scope = _tilt_free()
    offsets = _olf_offsets(scope)
    prompts = []
    answers = iter(["rock 0x480", "y"])
    procedure = [StepSpec("tilt", "6.2", "tilt", "Alignment", max_attempts=1)]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts, keep=lambda p: next(answers)),
                             camera=_camera(scope), supervise="move").run(procedure)
    assert result.completed, result.reason      # the re-measure cost no attempt
    accepts = [p for p in prompts if "Accept?" in p]
    assert len(accepts) == 2
    assert "nimbus sees no tilt" in accepts[0] and "with OLf at +0x300" in accepts[0]
    assert "with OLf at +0x480" in accepts[1]
    assert max(abs(o) for o in offsets) == 0x480
    decisions = [r.decision for r in result.log.records]
    assert "OLf rock changed" in decisions and "'no tilt' accepted" in decisions


def test_no_tilt_not_accepted_hands_the_step_over():
    scope = _tilt_free()
    procedure = [StepSpec("tilt", "6.2", "tilt", "Alignment", max_attempts=1)]
    result = AlignmentEngine(scope, ask=_supervisor(scope, [], keep="n"),
                             camera=_camera(scope), supervise="move").run(procedure)
    assert not result.completed
    assert any(r.decision.startswith("hand over: the operator did not accept 'no tilt'")
               for r in result.log.records)


def test_rock_at_a_ba2_proposal_measures_the_tilt_again():
    scope = _misaligned()
    # Far enough off that a wider rock (a wider halo, a wider tolerance) still
    # leaves something to correct.
    scope.set_deflector("BA2", 0x6A90 + 0x400, 0x854C)
    offsets = _olf_offsets(scope)
    prompts = []
    applies = iter(["rock 0x400"])
    procedure = [StepSpec("tilt", "6.2", "tilt", "Alignment", max_attempts=1)]
    result = AlignmentEngine(
        scope, ask=_supervisor(scope, prompts, apply=lambda p: next(applies, "y")),
        camera=_camera(scope), supervise="move").run(procedure)
    assert result.completed, result.reason
    proposals = [p for p in prompts if "Apply?" in p]
    assert "'rock <counts>' (OLf rock, now 0x300" in proposals[0]
    assert "OLf rock, now 0x400" in proposals[1]
    assert max(abs(o) for o in offsets) == 0x400


def test_the_centring_offers_no_rock():
    scope = _misaligned()
    prompts = []
    procedure = [StepSpec("centre_dot", "6.2", "centre", "Alignment")]
    AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                    supervise="move").run(procedure)
    assert prompts and not any("rock <counts>" in p for p in prompts)


# --- the condenser aperture moved by nimbus (motorised on the F200, 2026-12-06) ---------


def _aperture_steps():
    return [s for s in nanobeam_procedure(target_cm=0x1000)
            if s.name in ("align_start", "haadf_out", "spot1_df_out", "ca_out")]


def test_sop_6_3_asks_the_operator_for_the_df_detector_and_nimbus_opens_the_cla():
    scope = _with_apertures(_misaligned())
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts)).run(_aperture_steps())
    assert result.completed, result.reason
    assert any("check that the DF detector is retracted" in p for p in prompts)
    assert not any("Remove the condenser aperture" in p for p in prompts)
    assert scope.aperture_moves == [("CLA", 0)]
    moved = next(r for r in result.log.records if r.decision == "CLA to hole 0")
    assert moved.decided_by == "engine" and moved.reasoning["hole_before"] == 2


def test_without_aperture_control_the_operator_removes_the_cla():
    scope = _misaligned()                       # no set_aperture_hole
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts)).run(_aperture_steps())
    assert result.completed, result.reason
    assert any(p.startswith("[SOP 6.3] Remove the condenser aperture.") for p in prompts)
    left = next(r for r in result.log.records if r.decision == "CLA left to the operator")
    assert left.reasoning["why"] == "this server cannot move apertures"


def test_a_declared_false_capability_is_respected():
    scope = _with_apertures(_misaligned())
    scope.declared_capabilities = {"aperture_control": False}
    AlignmentEngine(scope, ask=_operator(scope, [])).run(_aperture_steps())
    assert scope.aperture_moves == []


def test_a_failed_aperture_move_goes_to_the_operator_with_the_reason():
    scope = _with_apertures(_misaligned(), fail=True)
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts)).run(_aperture_steps())
    assert result.completed, result.reason
    asked = next(p for p in prompts if "Remove the condenser aperture" in p)
    assert "nimbus could not: the move failed: RuntimeError" in asked
    # What the operator left is read back and recorded (2026-12-07): here the
    # mock operator did nothing, so the CLA still reads hole 2.
    read = next(r for r in result.log.records if r.decision.startswith("CLA read as hole"))
    assert read.decision == "CLA read as hole 2 after the operator"
    assert read.reasoning["expected_hole"] == 0 and read.reasoning["matches"] is False


def test_the_small_cla_goes_in_by_its_hole_when_the_operator_named_it():
    scope = _with_apertures(_misaligned())
    steps = [s for s in nanobeam_procedure(target_cm=0x1000) if s.name == "insert_small_ca"]
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts),
                             small_cla_hole=4).run(steps)
    assert result.completed, result.reason
    assert scope.aperture_moves == [("CLA", 4)] and prompts == []
    # Not named: the operator inserts it, as before.
    scope = _with_apertures(_misaligned())
    prompts = []
    AlignmentEngine(scope, ask=_operator(scope, prompts)).run(steps)
    assert scope.aperture_moves == []
    assert any("Insert the smallest condenser aperture" in p for p in prompts)


def test_nimbus_retracts_the_haadf_at_sop_6_3_and_the_operator_still_checks_the_df():
    scope = _with_haadf(_with_apertures(_misaligned()))
    prompts = []
    result = AlignmentEngine(scope, ask=_operator(scope, prompts)).run(_aperture_steps())
    assert result.completed, result.reason
    assert scope.haadf == {"inserted": False, "retracts": 1}
    assert not any("Retract the HAADF" in p for p in prompts)
    assert any("nimbus has retracted the HAADF" in p for p in prompts)
    assert any(r.decision == "HAADF retracted" and r.decided_by == "engine"
               for r in result.log.records)


def test_a_haadf_nimbus_cannot_retract_goes_to_the_operator():
    for scope, why in ((_misaligned(), "this server cannot move the detector"),
                       (_with_haadf(_misaligned(), fail=True), "the retract failed")):
        prompts = []
        result = AlignmentEngine(scope, ask=_operator(scope, prompts)).run(_aperture_steps())
        assert result.completed, result.reason
        asked = next(p for p in prompts if "Retract the HAADF detector" in p)
        left = next(r for r in result.log.records if r.decision == "HAADF left to the operator")
        assert left.reasoning["why"].startswith(why)
        assert ("nimbus could not" in asked) == ("failed" in why)


# --- the per-CM loop (operator procedure, 2026-12-11) --------------------------------------

from nimbus.microscopes.mock import DetectorMockMicroscope  # noqa: E402
from nimbus.alignments.nanobeam.procedure import per_cm_procedure  # noqa: E402


def test_the_per_cm_loop_runs_at_cm_2000_to_8000_in_the_sop_order():
    steps = per_cm_procedure()
    names = [s.name for s in steps]
    assert names[0] == "start_state"
    raises = [s for s in steps if s.kind == "set_lens"]
    assert [s.params for s in raises] == [{"lens": "CM", "value": cm}
                                          for cm in (0x2000, 0x4000, 0x6000, 0x8000)]
    block = [s for s in steps if s.name.startswith("cm_2000_")]
    assert [s.sop for s in block] == ["3.1", "3.2", "3.3", "3.5", "3.5", "3.6", "3.7", "3.8",
                                      "3.8", "3.8", "3.9", "3.10", "3.11", "3.12", "3.13",
                                      "3.14", "3.14", "3.14"]
    # CL3 is focused in MAG only; ALIGN gets OLf, BA2, BA1, CA, PLA.
    assert all(s.mode == "MAG" for s in steps if s.kind == "haadf_focus")
    assert all(s.mode == "Alignment" for s in steps
               if s.kind in ("olf_condense", "tilt", "olf_back", "aperture"))
    # The tilt is judged on the OLf-condensed beam, not by rocking.
    assert all(s.params == {"rock": 0} for s in steps if s.kind == "tilt")
    assert names.index("cm_2000_olf_condense") < names.index("cm_2000_tilt") \
        < names.index("cm_2000_centre") < names.index("cm_2000_olf_back") \
        < names.index("cm_2000_ca_in") < names.index("cm_2000_aperture_check")


def test_the_per_cm_loop_ends_at_the_final_cm_and_checks_its_arguments():
    names = [s.name for s in per_cm_procedure(final_cm=0x5000)]
    assert [n for n in names if n.endswith("_raise")] == ["cm_2000_raise", "cm_4000_raise",
                                                         "cm_5000_raise"]
    with pytest.raises(ValueError):
        per_cm_procedure(final_cm=0x1000)
    with pytest.raises(ValueError):
        per_cm_procedure(cm_step=0)


def _loop_scope():
    """MAG on the specimen after the CM 0 STEM alignment: small CA (hole 2) and HAADF in."""
    scope = DetectorMockMicroscope(haadf_inserted=True)
    scope.select_function_mode("MAG")
    return _with_apertures(scope)


def _loop_operator(scope, prompts, condense_to=0x8817, back="done"):
    """Says 'done'; condenses with the OLf knob (off FLC) and turns it back when asked."""
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]

    def ask(prompt):
        prompts.append(prompt)
        if "Condense the beam with OLf" in prompt:
            scope.set_lens_for_test("OLf", condense_to)
        if "turn the OLf knob back" in prompt:
            if back == "done":
                scope.set_lens_for_test("OLf", reference)
            return back
        return "done"
    return ask


def test_the_per_cm_loop_by_hand_completes_with_olf_back_and_no_cl3_written():
    scope = _loop_scope()
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    prompts = []
    result = AlignmentEngine(scope, ask=_loop_operator(scope, prompts), camera=None,
                             small_cla_hole=2, olf_max=reference + 0x1000).run(
        per_cm_procedure(final_cm=0x4000))
    assert result.completed, result.reason
    state = scope.get_optics_state()
    assert state["lenses"]["CM"] == {"value": 0x4000, "flc": True}
    assert state["lenses"]["OLf"]["value"] == reference
    # By hand nimbus writes CM only: CL3 is the operator's (in MAG), OLf the knob's.
    written = {kw["name"] for name, kw in scope.calls if name == "set_lens_flc"}
    assert written == {"CM"}
    # The CA out and back in, and the HAADF out and in, at every CM.
    assert scope.aperture_moves == [("CLA", 0), ("CLA", 2)] * 2
    assert scope.haadf_inserted is True
    assert sum(1 for n, _ in scope.calls if n == "retract_detector") == 2
    # Every OLf return was read back at the reference.
    backs = [r for r in result.log.records if r.decision == "OLf back to the reference"]
    assert len(backs) == 2 * 2
    assert [r.reasoning["how"] for r in backs] == ["turned back by the operator",
                                                   "already at the reference"] * 2
    # The knob was never left dead: OLf ends off FLC, at the reference.
    assert state["lenses"]["OLf"] == {"value": reference, "flc": False}
    condensed = [r for r in result.log.records if r.decision == "OLf condensed"]
    assert [r.reasoning["olf_offset"] for r in condensed] == ["+0x800"] * 2
    # The operator was told the maximum and asked for CL3 on the HAADF image.
    assert any("Condense the beam with OLf" in p and f"{reference + 0x1000:#06x}" in p
               for p in prompts)
    assert any("Focus the HAADF image" in p and "CL3 only" in p for p in prompts)
    assert any("Rock OLf" in p and "maximum" in p for p in prompts)
    assert any("Beam Align 2" in p and "condensed spot" in p for p in prompts)
    assert any("with PLA" in p for p in prompts)


def test_a_condense_above_the_maximum_olf_is_handed_back():
    scope = _loop_scope()
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    prompts = []
    # Too far, then within the maximum when handed back (and on the retry).
    values = iter([reference + 0x1800, reference + 0x0800, reference + 0x0800])

    def ask(prompt):
        prompts.append(prompt)
        if "Condense the beam with OLf" in prompt or "condense at or below" in prompt:
            scope.set_lens_for_test("OLf", next(values))
        if "turn the OLf knob back" in prompt:
            scope.set_lens_for_test("OLf", reference)
        return "done"

    procedure = [s for s in per_cm_procedure(final_cm=0x2000)
                 if s.name in ("cm_2000_olf_condense", "cm_2000_olf_back")]
    result = AlignmentEngine(scope, ask=ask, camera=None,
                             olf_max=reference + 0x1000).run(procedure)
    assert result.completed, result.reason
    assert any("above the maximum OLf" in p for p in prompts)
    decisions = [r.decision for r in result.log.records]
    assert decisions.count("OLf above the maximum") == 1 and "OLf condensed" in decisions
    assert scope.get_optics_state()["lenses"]["OLf"]["value"] == reference


def test_the_camera_tilt_on_the_held_beam_never_touches_olf():
    """3.8 by the camera: BA2 corrected with OLf held where the operator condensed it."""
    scope = _misaligned()
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    # The simulator shows its halo on the + side of OLf: hold OLf there.
    scope.set_lens_for_test("OLf", reference + 0x300)
    offsets = _olf_offsets(scope)
    prompts = []
    procedure = [StepSpec("tilt", "3.8", "tilt", "Alignment", params={"rock": 0})]
    result = AlignmentEngine(scope, ask=_supervisor(scope, prompts), camera=_camera(scope),
                             supervise="step").run(procedure)
    assert result.completed, result.reason
    assert offsets == []                       # no OLf write at all
    go = next(p for p in prompts if "Type 'go'" in p)
    assert "OLf held" in go and "rock <counts>" not in go
    judged = next(r for r in result.log.records if r.decision.startswith("halo judged"))
    assert judged.decision == "halo judged at OLf +0x0"


def test_write_puts_olf_back_under_flc_and_the_knob_is_freed_before_the_next_olf_step():
    scope = _loop_scope()
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    prompts = []
    procedure = [s for s in per_cm_procedure(final_cm=0x4000)
                 if s.name in ("cm_2000_olf_condense", "cm_2000_olf_back",
                               "cm_4000_rock_check")]
    result = AlignmentEngine(scope, ask=_loop_operator(scope, prompts, back="write"),
                             camera=None).run(procedure)
    assert result.completed, result.reason
    decisions = [r.decision for r in result.log.records]
    assert "OLf reference written" in decisions
    # Before the operator rocks again, the FLC hold is released: the knob works.
    assert decisions.index("OLf released for the knob") > decisions.index("OLf reference written")
    assert scope.get_optics_state()["lenses"]["OLf"]["flc"] is False
    back = next(r for r in result.log.records if r.decision == "OLf back to the reference")
    assert back.reasoning["how"] == "written under FLC (operator's choice)"
    assert back.reasoning["olf_after"] == hex(reference)


def test_a_camera_rock_that_would_pass_the_maximum_olf_goes_to_the_operator():
    """Refused mid-step, the rock would end the run; the step is taken by hand instead."""
    scope = _misaligned()
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    offsets = _olf_offsets(scope)
    prompts = []
    procedure = [StepSpec("aperture_check", "3.11", "aperture", "Alignment")]
    result = AlignmentEngine(scope, ask=_operator(scope, prompts), camera=_camera(scope),
                             olf_rock=0x1000, olf_max=reference + 0x800).run(procedure)
    assert result.completed, result.reason
    assert offsets == []
    assert any(r.decision == "OLf rock past the maximum: taken by hand"
               for r in result.log.records)
    assert any("centre the condenser aperture" in p for p in prompts)
