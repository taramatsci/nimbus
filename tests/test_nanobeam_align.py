"""``align_nanobeam``: the nanobeam alignment as one block (2026-12-13)."""

from __future__ import annotations

import json

import pytest

from nimbus.alignments.nanobeam.align import (
    BASELINE_FILE, DECISIONS_FILE, align_nanobeam)
from nimbus.alignments.nanobeam.normal_stem import return_to_normal_stem
from tests.test_nanobeam_procedure import _loop_operator, _loop_scope


def _reference(scope):
    return scope.get_optics_state()["lenses"]["OLf"]["value"]


def test_it_aligns_saves_the_baseline_and_writes_every_decision(tmp_path):
    scope = _loop_scope()
    ref = _reference(scope)
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=ref + 0x1000,
                       session_dir=tmp_path, final_cm=0x4000, small_cla_hole=2)
    assert a.completed, a.reason
    state = scope.get_optics_state()["lenses"]
    assert state["CM"]["value"] == 0x4000 and state["OLf"]["value"] == ref
    assert (tmp_path / BASELINE_FILE).exists() and a.baseline["modes"]
    lines = (tmp_path / DECISIONS_FILE).read_text().splitlines()
    assert len(lines) == len(a.log.records) > 0
    assert set(a.judged_by.values()) == {"operator"}
    json.dumps(a.summary())                       # archivable as extra_parameters


def test_the_decisions_go_beside_an_archive_with_later_ones_included(tmp_path):
    from nimbus.alignments.decision_records import DecisionRecord

    scope = _loop_scope()
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=_reference(scope) + 0x1000,
                       session_dir=tmp_path / "s", final_cm=0x2000, small_cla_hole=2)
    a.log.add(DecisionRecord(step="capture", decided_by="operator", decision="start the scan"))
    path = a.write_decisions(tmp_path / "run")
    assert path.read_text().count("start the scan") == 1
    assert a.decisions_path.read_text().count("start the scan") == 1


def test_an_abort_is_not_raised_and_the_log_is_still_written(tmp_path):
    scope = _loop_scope()
    a = align_nanobeam(scope, ask=lambda prompt: "abort", olf_max=_reference(scope) + 0x1000,
                       session_dir=tmp_path, final_cm=0x2000, small_cla_hole=2)
    assert not a.completed and a.stopped_at
    assert (tmp_path / DECISIONS_FILE).exists()


def test_olf_max_is_required(tmp_path):
    with pytest.raises(ValueError, match="olf_max"):
        align_nanobeam(_loop_scope(), ask=input, olf_max=None, session_dir=tmp_path)


def test_the_saved_baseline_takes_the_column_back(tmp_path):
    scope = _loop_scope()
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=_reference(scope) + 0x1000,
                       session_dir=tmp_path, final_cm=0x2000, small_cla_hole=2)
    report = return_to_normal_stem(scope, a.baseline, ask=lambda p: "done")
    assert report["mismatches"] == {} and "CM" in report["released"]


def test_a_later_session_can_name_the_alignment_from_its_folder(tmp_path):
    from nimbus.alignments.nanobeam.align import copy_decisions, load_alignment_summary

    scope = _loop_scope()
    a = align_nanobeam(scope, ask=_loop_operator(scope, []), olf_max=_reference(scope) + 0x1000,
                       session_dir=tmp_path / "s", final_cm=0x2000, small_cla_hole=2)
    assert load_alignment_summary(tmp_path / "s") == json.loads(json.dumps(a.summary()))
    copied = copy_decisions(tmp_path / "s", tmp_path / "run")
    assert copied.read_text() == a.decisions_path.read_text()
    with pytest.raises(FileNotFoundError):
        load_alignment_summary(tmp_path / "empty")


def test_the_simulated_column_aligns(tmp_path):
    from nimbus.alignments.nanobeam.simulated import simulated_column

    col = simulated_column(say=None)
    a = align_nanobeam(col.microscope, ask=col.ask, olf_max=col.olf_max, session_dir=tmp_path,
                       final_cm=0x4000, small_cla_hole=col.small_cla_hole)
    assert a.completed, a.reason
