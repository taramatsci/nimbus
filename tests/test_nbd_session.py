"""The guided session, rehearsed against the detector-aware mock."""

from __future__ import annotations

import json

import numpy as np

import pytest

from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.tools.nbd_session import STEPS, run_session


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    for name in ("NIMBUS_CATALOG_HOST", "NIMBUS_CATALOG_PAT"):
        monkeypatch.delenv(name, raising=False)


def _operator(answers=None, scope=None):
    """Answers by keyword: run every step, agree to everything, take defaults.

    With ``scope``, also works the knobs of the per-CM loop: CL3 to the
    simulator's focus when asked to focus the HAADF image, BA1 most of the way
    back after the CM step, OLf condensed to the side where the simulator
    shows its halo, and turned back.
    """
    asked = []
    knob = {}

    def ask(prompt):
        asked.append(prompt)
        if scope is not None:
            olf = scope.get_optics_state()["lenses"]["OLf"]["value"]
            knob.setdefault("reference", olf)
            if "Focus the HAADF image" in prompt:
                # CL3 to the simulator's focus for this CM (FLC is global).
                cm = scope.get_optics_state()["lenses"]["CM"]["value"]
                scope.set_flc_for_test("CL3", int(round(scope.beam_model.cl3_focus(cm))))
            if "Move to a nearby vacuum region" in prompt:
                # The simulated beam walks ~110 px per 0x2000 of CM: an operator
                # would see it at the screen edge and bring it most of the way
                # back with BA1, leaving the camera the rest.
                state = scope.get_optics_state()
                x, y = scope.beam_model.centring_ba1(state)
                bx, by = state["deflectors"]["BA1"]
                scope.set_deflector("BA1", int(bx + 0.7 * (x - bx)), int(by + 0.7 * (y - by)))
            if "Condense the beam with OLf" in prompt:
                scope.set_lens_for_test("OLf", knob["reference"] + 0x100)
            if "turn the OLf knob back" in prompt:
                scope.set_lens_for_test("OLf", knob["reference"])
        for key, reply in (answers or {}).items():
            if key in prompt:
                return reply
        if "run / skip / quit" in prompt:
            return "run"
        if "[y/n]" in prompt:
            return "y"
        if "'done'" in prompt:
            return "done"
        if "Type 'go'" in prompt:
            return "go"
        if "Apply?" in prompt or "Keep it?" in prompt or "Accept?" in prompt:
            return "y"
        if "Sample id" in prompt:
            return "fkf-au-20261111-01"
        if "Final CM" in prompt:
            return "2000"
        if "Maximum OLf" in prompt:
            return "0x9017"
        return ""  # take the default
    return ask, asked


def _scope():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.select_function_mode("Alignment")
    return scope


def test_a_full_rehearsal_answers_every_step(tmp_path):
    scope = _scope()
    ask, _ = _operator(scope=scope)
    session = run_session(scope, ask=ask, out=tmp_path)
    results = json.loads((tmp_path / "session.json").read_text())
    assert [k for k in results] == [s[0] for s in STEPS]
    failed = {k: v for k, v in results.items() if v["status"] != "done"}
    assert not failed, failed
    assert results["s07_flc_per_mode"]["model"] == "shared"  # as on the F200, 2026-11-16
    # Each mode switch records what the archive would say about the
    # mode-dependent readouts (ALIGN guard, GetProbeMode in STEM).
    trips = results["s05_mode_switch"]["switches"]
    assert [t["to"] for t in trips] == ["Alignment", "MAG", "Alignment"]
    assert all({"probe_mode", "magnification", "camera_length"} <= set(t["readouts"])
               for t in trips)
    assert results["s06_flc_writes"]["CL3"]["back_to_start"] is True
    assert results["s06_flc_writes"]["OLf"]["release_returns_to_panel_value"] is True
    assert results["s10_haadf"]["ended_as_started"] is True
    assert results["s13_tiny_scan"]["done"] == 16
    assert (tmp_path / "screen_camera_frame.npy").exists()
    assert (tmp_path / "alignment_decisions.jsonl").exists()
    assert list(session.results) == list(results)


def test_answered_steps_are_not_asked_again(tmp_path):
    scope = _scope()
    first, _ = _operator({"[s02_screen_index]": "quit"})
    run_session(scope, ask=first, out=tmp_path)
    done = json.loads((tmp_path / "session.json").read_text())
    assert set(done) == {"s00_server", "s01_snapshot"}
    again, asked = _operator({"[s04_camera_frame]": "quit"})
    run_session(scope, ask=again, out=tmp_path)
    assert not any("[s01_snapshot]" in p for p in asked)
    assert "s02_screen_index" in json.loads((tmp_path / "session.json").read_text())


def test_a_skipped_write_step_writes_nothing(tmp_path):
    scope = _scope()
    ask, _ = _operator({"[s06_flc_writes]": "skip"})
    steps = [s for s in STEPS if s[0] in ("s01_snapshot", "s06_flc_writes")]
    run_session(scope, ask=ask, out=tmp_path, steps=steps)
    assert not any(c[0] == "set_lens_flc" for c in scope.calls)
    assert json.loads((tmp_path / "session.json").read_text())["s06_flc_writes"]["status"] == "skipped"


def test_a_stale_server_stops_the_session_before_anything_else(tmp_path):
    from nimbus.microscopes.server_build import read_server_build

    scope = _scope()
    scope.server_build = read_server_build({"server_build": {"revision": "old"},
                                            "routes": ["identify", "get_optics_state"]})
    ask, asked = _operator()
    run_session(scope, ask=ask, out=tmp_path)
    results = json.loads((tmp_path / "session.json").read_text())
    assert results["s00_server"]["status"] == "stale"
    assert "park_beam" in results["s00_server"]["missing_routes"]
    assert set(results) == {"s00_server"}



def test_a_client_with_no_revision_stops_the_session(tmp_path):
    """2026-11-26: n00 passed with client_revision null while a stale snapshot ran."""
    from nimbus.microscopes.server_build import ServerBuild
    from nimbus.tools.nbd_session import ROUTES_USED

    scope = _scope()
    scope.server_build = ServerBuild(build={"version": "2.1.0", "revision": "abc1234"},
                                     routes=frozenset(ROUTES_USED), client_version="2.1.0",
                                     client_revision=None)
    ask, _ = _operator()
    run_session(scope, ask=ask, out=tmp_path)
    results = json.loads((tmp_path / "session.json").read_text())
    assert results["s00_server"]["status"] == "stale"
    assert results["s00_server"]["why"] == "client has no revision"
    assert set(results) == {"s00_server"}

def test_an_error_in_one_step_is_recorded_and_the_session_goes_on(tmp_path):
    scope = _scope()

    def broken():
        raise RuntimeError("camera not answering")

    scope.get_beam_camera_settings = broken
    ask, _ = _operator({"[s04_camera_frame]": "quit"})
    run_session(scope, ask=ask, out=tmp_path)
    results = json.loads((tmp_path / "session.json").read_text())
    assert results["s03_camera_settings"]["status"] == "error"
    assert "camera not answering" in results["s03_camera_settings"]["error"]


def test_the_cli_knows_the_command():
    from nimbus.tools.__main__ import COMMANDS

    assert COMMANDS["nbd-session"][0] == "nimbus.tools.nbd_session"


# --- the next booking ----------------------------------------------------------------


def test_the_next_plan_rehearses_from_a_kept_alignment(tmp_path):
    from nimbus.tools.nbd_session import NEXT_STEPS
    from nimbus.alignments.nanobeam.normal_stem import capture_baseline, save_baseline

    baseline = save_baseline(capture_baseline(_scope()), tmp_path / "normal_stem_baseline.json")
    scope = _scope()
    # The alignment kept on the column on 2026-11-16, at its real values: the
    # simulator is anchored on that recorded alignment, so it renders them.
    for name, value in (("CL1", 0x67C0), ("CL2", 0x8515), ("CL3", 0xA419), ("CM", 0x4000)):
        scope.set_flc_for_test(name, value)
    scope.set_deflector("BA2", 0x6405, 0x83BC)
    scope.set_deflector("BA1", 0x7DD2 + 0x180, 0x74E0 - 0x100)  # probe off centre
    kept = scope.get_optics_state()
    decisions = tmp_path / "alignment_decisions.jsonl"
    decisions.write_text(json.dumps({"step": "end", "state_before": {
        "lenses": {n: kept["lenses"][n] for n in ("CL1", "CL2", "CL3", "CM", "OLf")},
        "deflectors": {n: kept["deflectors"][n] for n in ("BA1", "BA2", "CL_STIG", "PLA")},
    }}) + "\n")

    out = tmp_path / "next"
    ask, asked = _operator({"Keep the centred position": "n", "Probe exposure": "0.02"})
    run_session(scope, ask=ask, out=out, steps=NEXT_STEPS,
                options={"kept_alignment": str(decisions), "baseline": str(baseline)})
    results = json.loads((out / "session.json").read_text())

    assert [k for k in results] == [s[0] for s in NEXT_STEPS]
    failed = {k: v for k, v in results.items() if v["status"] != "done"}
    assert not failed, failed
    assert results["n01_kept_alignment"]["alignment_intact"] is True
    assert results["n01_kept_alignment"]["under_flc"] == ["CL1", "CL2", "CL3", "CM"]
    frames = results["n02_aligned_probe_frames"]
    assert set(frames["frames"]) == {"10ms", "50ms", "200ms"}
    assert frames["suggested_probe_exposure"] is not None
    centring = results["n03_camera_centre"]
    assert centring["converged"] is True, centring
    assert centring["kept"] is False and centring["restore_complete"] is True
    lut = results["n07_lut_hold"]
    assert lut["targeting"]["passed"] is True and lut["held"] is True, lut
    assert set(lut["patterns"]) == {"bright", "dark"}
    assert lut["df_ratio_bright_over_dark"] > 1.0
    assert scope.haadf_inserted              # back as it started
    assert results["n05_return_to_normal"]["complete"] is True
    assert sorted(results["n05_return_to_normal"]["released"]) == ["CL1", "CL2", "CL3", "CM"]
    assert (out / "normal_stem_baseline.json").exists()
    assert results["n06_record_baseline"]["warnings"] == []


def test_a_changed_kept_alignment_is_reported(tmp_path):
    from nimbus.tools.nbd_session import n01_kept_alignment, Session

    scope = _scope()
    scope.set_flc_for_test("CM", 0x4000)
    decisions = tmp_path / "d.jsonl"
    decisions.write_text(json.dumps({"step": "end", "state_before": {
        "lenses": {"CM": {"value": 0x4000, "flc": True}, "CL3": {"value": 0xA419, "flc": True}},
        "deflectors": {}}}) + "\n")
    session = Session(scope, lambda p: "", tmp_path / "o")
    session.options = {"kept_alignment": str(decisions)}
    entry = n01_kept_alignment(session)
    assert entry["alignment_intact"] is False
    assert "lens:CL3" in entry["differences"]


def test_every_done_step_prints_a_summary(tmp_path, capsys):
    ask, _ = _operator()
    run_session(_scope(), ask=ask, out=tmp_path, steps=STEPS[:2])
    out = capsys.readouterr().out
    assert "[s01_snapshot] done:" in out


def test_the_realign_plan_records_normal_stem_aligns_and_returns_to_it(tmp_path):
    from nimbus.tools.nbd_session import REALIGN_STEPS

    scope = _scope()                       # normal STEM, as after a restart
    out = tmp_path / "realign"
    ask, asked = _operator({"Keep the centred position": "n", "Probe exposure": "0.02",
                            "Final CM": "2000"})
    run_session(scope, ask=ask, out=out, steps=REALIGN_STEPS, options={})
    results = json.loads((out / "session.json").read_text())

    assert [k for k in results] == [s[0] for s in REALIGN_STEPS]
    assert "n01_kept_alignment" not in results
    # s12 judges on the camera and centres with BA1 on every run (2026-12-08).
    assert "n02_aligned_probe_frames" not in results and "n03_camera_centre" not in results
    before = results["r01_baseline_before"]
    assert before["used_by_n05"] is True and set(before["modes"]) == {"Alignment", "MAG"}
    assert (out / "normal_stem_baseline_start.json").exists()
    assert results["n05_return_to_normal"]["baseline_source"].endswith("(before aligning)")


def _clipped_camera(scope, cap_s=0.05):
    """The F200 Screen Camera of 2026-11-20: 12-bit, clipped; exposures above 50 ms not taken."""
    original = scope.acquire_beam_image

    def acquire(exposure_s):
        reply = dict(original(min(exposure_s, cap_s)))
        reply["image"] = np.minimum(np.asarray(reply["image"]).astype(np.int64) * 50,
                                    4095).astype(np.uint16)
        reply["exposure_s"] = min(exposure_s, cap_s)
        return reply

    scope.acquire_beam_image = acquire


def test_n02_sees_a_12_bit_camera_clip_and_an_exposure_it_did_not_get(tmp_path):
    from nimbus.tools.nbd_session import Session, n02_aligned_probe_frames

    scope = _scope()
    _clipped_camera(scope)
    ask, _ = _operator()
    result = n02_aligned_probe_frames(Session(scope, ask, tmp_path))
    frames = result["frames"]
    assert all(f["full_scale"] == 4095 and f["saturated_pixels"] > 0 for f in frames.values())
    assert frames["200ms"]["exposure_reached"] is False
    assert result["suggested_probe_exposure"] is None and "shorter" in result["advice"]


def test_redo_asks_a_finished_step_again_and_keeps_the_old_answer(tmp_path):
    from nimbus.tools.nbd_session import REALIGN_STEPS

    out = tmp_path / "s"
    ask, _ = _operator()
    steps = REALIGN_STEPS[:2]                     # n00, r01
    run_session(_scope(), ask=ask, out=out, steps=steps, options={})
    first = json.loads((out / "session.json").read_text())["r01_baseline_before"]
    run_session(_scope(), ask=ask, out=out, steps=steps, options={},
                redo=("r01_baseline_before",))
    results = json.loads((out / "session.json").read_text())
    assert results["r01_baseline_before__previous"]["recorded_utc"] == first["recorded_utc"]
    assert results["r01_baseline_before"]["recorded_utc"] != first["recorded_utc"]


def test_n05_finds_the_r01_baseline_after_a_restart(tmp_path):
    from nimbus.tools.nbd_session import Session, n05_return_to_normal, r01_baseline_before

    scope = _scope()
    ask, _ = _operator()
    r01_baseline_before(Session(scope, ask, tmp_path))
    restarted = Session(scope, ask, tmp_path)          # a new invocation: no options
    result = n05_return_to_normal(restarted)
    assert result.get("baseline_source", "").endswith("(before aligning)")


# --- the 2026-11-20 slip: column left aligned, "baseline" taken of it -------------


def _aligned(scope):
    """The column as s12 left it: condenser under FLC, BA2 at the aligned tilt."""
    for name, value in (("CL1", 0x67C0), ("CL2", 0x8515), ("CL3", 0xA100), ("CM", 0x4000)):
        scope.set_flc_for_test(name, value)
    scope.set_deflector("BA2", 0x6400, 0x83DC)
    return scope


def test_n06_refuses_to_save_a_baseline_of_an_aligned_column(tmp_path):
    from nimbus.tools.nbd_session import Session, n06_record_baseline

    ask, _ = _operator()                       # the operator says "normal STEM: y"
    entry = n06_record_baseline(Session(_aligned(_scope()), ask, tmp_path))
    assert entry["status"].startswith("refused")
    assert not (tmp_path / "normal_stem_baseline.json").exists()
    assert any("under FLC" in w for w in entry["warnings"])


def test_r01_refuses_too_and_hands_n05_nothing(tmp_path):
    from nimbus.tools.nbd_session import Session, r01_baseline_before

    ask, _ = _operator()
    session = Session(_aligned(_scope()), ask, tmp_path)
    entry = r01_baseline_before(session)
    assert entry["status"].startswith("refused")
    assert not (tmp_path / "normal_stem_baseline_start.json").exists()
    assert not getattr(session, "options", {}).get("baseline")


def test_a_refused_baseline_is_asked_again_on_the_next_run(tmp_path):
    from nimbus.tools.nbd_session import REALIGN_STEPS

    steps = [st for st in REALIGN_STEPS if st[0] == "n06_record_baseline"]
    ask, _ = _operator()
    run_session(_aligned(_scope()), ask=ask, out=tmp_path, steps=steps, options={})
    first = json.loads((tmp_path / "session.json").read_text())["n06_record_baseline"]
    assert first["status"] != "done"
    run_session(_scope(), ask=ask, out=tmp_path, steps=steps, options={})   # now normal
    second = json.loads((tmp_path / "session.json").read_text())["n06_record_baseline"]
    assert second["status"] == "done" and second["warnings"] == []


def test_n05_without_a_baseline_stops_the_session_before_n06(tmp_path):
    from nimbus.tools.nbd_session import REALIGN_STEPS

    steps = [st for st in REALIGN_STEPS if st[0] in ("n05_return_to_normal", "n06_record_baseline")]
    ask, asked = _operator()
    run_session(_aligned(_scope()), ask=ask, out=tmp_path, steps=steps, options={})
    results = json.loads((tmp_path / "session.json").read_text())
    assert results["n05_return_to_normal"]["status"] == "stopped"
    assert "NOT being returned" in results["n05_return_to_normal"]["why"]
    assert "n06_record_baseline" not in results


def test_n07_flags_an_exposure_it_did_not_get(tmp_path):
    from nimbus.tools.nbd_session import Session, n07_lut_hold

    scope = _scope()
    original = scope.acquire_ed_at

    def capped(position, exposure, **kwargs):
        held = original(position, min(exposure, 0.0517), **kwargs)
        held.frame.exposure_s = 0.0517
        return held

    scope.acquire_ed_at = capped
    ask, _ = _operator({"TVCAM_B exposure": "0.1"})
    out = n07_lut_hold(Session(scope, ask, tmp_path))
    assert out["exposures_reached"] is False
    assert all(p["exposure_reached"] is False for p in out["patterns"].values())
    assert all(p["full_scale"] is not None for p in out["patterns"].values())


def test_s12_hands_the_centroid_steps_to_the_camera_and_keeps_focus_by_hand(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()
    ask, asked = _operator({"Probe exposure": "0.02"}, scope=scope)
    entry = s12_manual_alignment(Session(scope, ask, tmp_path))
    assert entry["completed"], entry["reason"]
    assert entry["procedure"] == "per_cm_loop_2026-12-11"
    assert entry["final_cm"] == "0x2000" and entry["olf_max"] == "0x9017"
    assert entry["camera_for"] == ["aperture", "centre", "tilt"]
    assert entry["supervise"] == "move"
    assert {"cm_2000_tilt", "cm_2000_centre", "cm_2000_aperture_check",
            "cm_2000_pla"} <= set(entry["judged_by_camera"])
    assert {"cm_2000_haadf_focus", "cm_2000_olf_condense", "cm_2000_stig",
            "cm_2000_haadf_touch_up"} <= set(entry["judged_by_operator"])
    assert any("Maximum OLf value" in p and "OLf reads 0x8017" in p for p in asked)
    assert any("Apply?" in p for p in asked)
    assert (tmp_path / entry["decisions"]).exists()


def test_s12_with_no_camera_steps_is_the_recorded_manual_alignment(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    ask, asked = _operator({"Judge which steps": "none"})
    entry = s12_manual_alignment(Session(_scope(), ask, tmp_path))
    assert entry["completed"], entry["reason"]
    assert entry["judged_by_camera"] == [] and entry["supervise"] == "off"
    assert not any("Apply?" in p or "Type 'go'" in p for p in asked)


def _n04_operator(scope, returns_on_try):
    """Presses the probe size to index 4; sets it back only on try ``returns_on_try``."""
    state = {"back_tries": 0}

    def spot(index):
        scope._optics_here()["preset"]["spot_size_index"] = index

    start = scope.get_optics_state()["spot_size_index"]
    default, _ = _operator()

    def ask(prompt):
        if "Press probe size" in prompt:
            spot(4)
            return "done"
        if "probe size" in prompt.lower() and "'done'" in prompt:
            state["back_tries"] += 1
            if state["back_tries"] >= returns_on_try:
                spot(start)
            return "done"
        return default(prompt)
    return ask, state


def test_n04_does_not_finish_until_the_spot_size_reads_back(tmp_path):
    """2026-11-26: n04 finished with the spot left at index 4."""
    from nimbus.tools.nbd_session import NEXT_STEPS

    scope = _scope()
    ask, state = _n04_operator(scope, returns_on_try=2)
    steps = [s for s in NEXT_STEPS if s[0] == "n04_probe_size_follow_up"]
    run_session(scope, ask=ask, out=tmp_path, steps=steps)
    entry = json.loads((tmp_path / "session.json").read_text())["n04_probe_size_follow_up"]
    assert entry["status"] == "done" and entry["back_as_before"] is True
    assert state["back_tries"] == 2


def test_n04_stops_when_the_spot_size_never_comes_back(tmp_path):
    from nimbus.tools.nbd_session import N04_RETURN_TRIES, NEXT_STEPS

    scope = _scope()
    ask, state = _n04_operator(scope, returns_on_try=99)
    steps = [s for s in NEXT_STEPS if s[0] == "n04_probe_size_follow_up"]
    run_session(scope, ask=ask, out=tmp_path, steps=steps)
    entry = json.loads((tmp_path / "session.json").read_text())["n04_probe_size_follow_up"]
    assert entry["status"] == "stopped" and "index 4" in entry["why"]
    assert state["back_tries"] == 1 + N04_RETURN_TRIES


def test_s12_asks_the_move_limits_and_records_them(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()
    ask, asked = _operator({"Probe exposure": "0.02", "Largest single BA2 move": "0x200"},
                           scope=scope)
    entry = s12_manual_alignment(Session(scope, ask, tmp_path))
    assert entry["completed"], entry["reason"]
    assert any("Largest single BA1 move" in p for p in asked)
    assert any("Largest single PLA move" in p for p in asked)
    assert not any("Largest single CL_STIG move" in p for p in asked)  # stigmation not chosen
    assert entry["move_limits"]["BA2"] == 0x200 and entry["move_limits"]["BA1"] == 0x480


def test_s12_asks_the_olf_rock_and_records_it(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()
    ask, asked = _operator({"Probe exposure": "0.02", "OLf rock for the aperture": "0x400"},
                           scope=scope)
    entry = s12_manual_alignment(Session(scope, ask, tmp_path))
    assert entry["completed"], entry["reason"]
    rock = next(p for p in asked if "OLf rock for the aperture check" in p)
    assert "[0x1000]" in rock                    # the operator's step is the default
    assert entry["olf_rock"] == "0x400"


def test_s12_refuses_a_maximum_olf_not_above_the_current_value(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()
    maxima = iter(["8000", "zz", "9017"])
    ask, asked = _operator({"Maximum OLf": None, "Judge which steps": "none"}, scope=scope)

    def operator(prompt):
        if "Maximum OLf" in prompt:
            asked.append(prompt)
            return next(maxima)
        return ask(prompt)

    entry = s12_manual_alignment(Session(scope, operator, tmp_path))
    assert entry["completed"], entry["reason"]
    assert entry["olf_max"] == "0x9017"
    assert sum("Maximum OLf value" in p for p in asked) == 3


def test_s12_opens_the_cla_itself_and_inserts_the_small_one_by_the_hole_given(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()
    ask, asked = _operator({"Probe exposure": "0.02", "CLA hole is the small": "3"}, scope=scope)
    entry = s12_manual_alignment(Session(scope, ask, tmp_path))
    assert entry["completed"], entry["reason"]
    assert entry["small_cla_hole"] == 3
    assert not any("Remove the condenser aperture" in p for p in asked)
    assert scope.aperture_holes["CLA"] == 3      # out at 3.5, the small one back in at 3.10


def test_a_failed_alignment_still_writes_its_decisions_and_a_redo_does_not_overwrite(tmp_path):
    """2026-12-04: the failed 45-minute attempt's log was never written."""
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()
    real = scope.acquire_beam_image
    frames = {"n": 0}

    def fails_on_the_fifth(exposure_s):
        frames["n"] += 1
        if frames["n"] == 5:
            raise KeyboardInterrupt   # not handed to the operator: ends the run
        return real(exposure_s)

    scope.acquire_beam_image = fails_on_the_fifth
    ask, _ = _operator({"Probe exposure": "0.02"}, scope=scope)
    with pytest.raises(KeyboardInterrupt):
        s12_manual_alignment(Session(scope, ask, tmp_path))
    first = tmp_path / "alignment_decisions.jsonl"
    rows = first.read_text().splitlines()
    assert len(rows) > 3, "the failed attempt's decisions were written"

    scope.acquire_beam_image = real
    entry = s12_manual_alignment(Session(scope, ask, tmp_path))
    assert entry["decisions"] == "alignment_decisions_2.jsonl"
    assert first.read_text().splitlines() == rows     # untouched
    # The second attempt's check frames sit beside its log, under its number.
    assert any((tmp_path / "alignment_frames_2").glob("*.png"))


def test_a_failed_s12_names_its_decision_file_in_the_session(tmp_path):
    from nimbus.tools.nbd_session import Session, s12_manual_alignment

    scope = _scope()

    def broken(name, x, y):
        raise RuntimeError("EOS3 refused the write")

    scope.set_deflector = broken
    ask, _ = _operator({"Probe exposure": "0.02"}, scope=scope)
    with pytest.raises(RuntimeError) as err:
        s12_manual_alignment(Session(scope, ask, tmp_path))
    assert err.value.nbd_saved == {"decisions": "alignment_decisions.jsonl"}
    assert (tmp_path / "alignment_decisions.jsonl").exists()
