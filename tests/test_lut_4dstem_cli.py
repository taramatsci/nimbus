"""``nimbus lut-4dstem``: the plan first, nothing moves without 'scan'."""

from __future__ import annotations

import pytest

from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.tools import lut_4dstem as cli

ARGS = ["--sample-id", "fkf-au-20261119-01", "--scan-shape", "4x4", "--step-m", "10e-9",
        "--exposure", "3/58", "--survey-shape", "200x200", "--image-size", "3",
        "--binning", "2"]


def _scope():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def test_the_command_is_registered():
    from nimbus.tools.__main__ import COMMANDS

    assert COMMANDS["lut-4dstem"][0] == "nimbus.tools.lut_4dstem"


def test_nothing_moves_unless_the_operator_types_scan(capsys):
    scope = _scope()
    assert cli.main(ARGS, microscope=scope, ask=lambda prompt: "no") == 1
    assert scope.calls == []
    out = capsys.readouterr().out
    assert "16 patterns" in out and "HAADF OUT once" in out and "scientist present" in out


def test_a_confirmed_scan_runs_and_reports_its_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    assert cli.main(ARGS, microscope=scope, ask=lambda prompt: "scan") == 0
    out = capsys.readouterr().out
    assert "16/16 patterns" in out
    assert "targeting before: pass: ladder r" in out
    assert "hold correlation" in out and "time per point" in out
    # Per-call timing (2026-11-27): the summary follows the checks.
    assert "Timing over 16 point(s)" in out and "transport" in out
    assert "mock.frame" in out


def test_step_and_region_cannot_both_be_given():
    import pytest

    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(ARGS + ["--region", "0,0,100,100"])


def test_the_progress_line_shows_count_bar_rate_and_eta():
    line = cli.progress_line(37, 100, 3.2, width=10)
    assert "37/100" in line and "[####......]" in line
    assert "3.2 s/pt" in line and "ETA 3m22s" in line
    assert "ETA" not in cli.progress_line(100, 100, 3.2)


def test_a_scan_shows_its_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    cli.main(ARGS, microscope=_scope(), ask=lambda prompt: "scan")
    assert "16/16 [" in capsys.readouterr().out


def test_the_plan_says_how_the_mdp_will_be_used(capsys):
    cli.main(ARGS, microscope=_scope(), ask=lambda prompt: "no")
    assert "held across the scan" in capsys.readouterr().out
    cli.main(ARGS + ["--no-mdp-hold", "--no-camera-cache", "--snapshot-camera", "detectorext"],
             microscope=_scope(), ask=lambda prompt: "no")
    assert "one session per point" in capsys.readouterr().out


def test_no_mdp_hold_reaches_the_scan(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    cli.main(ARGS + ["--no-mdp-hold", "--no-camera-cache", "--snapshot-camera", "detectorext"],
             microscope=scope, ask=lambda prompt: "scan")
    assert "mdp_hold_begin" not in [name for name, _ in scope.calls]


def test_a_bad_sample_id_is_refused_before_the_plan(capsys):
    scope = _scope()
    bad = ["--sample-id" if a == "--sample-id" else a for a in ARGS]
    bad[bad.index("--sample-id") + 1] = "fkf-au-20112026-01"     # DDMMYYYY
    assert cli.main(bad, microscope=scope, ask=lambda prompt: "scan") == 2
    out = capsys.readouterr().out
    assert "invalid preparation date" in out and "LUT 4D-STEM for" not in out
    assert scope.calls == []


def test_the_plan_names_the_point_settle_and_setup(capsys):
    cli.main(ARGS, microscope=_scope(), ask=lambda prompt: "no")
    out = capsys.readouterr().out
    assert "point settle 0.1 s" in out and "set once" in out
    cli.main(ARGS + ["--point-settle", "0.2", "--setup-every-point"], microscope=_scope(),
             ask=lambda prompt: "no")
    out = capsys.readouterr().out
    assert "point settle 0.2 s" in out and "every point" in out


def test_the_point_options_reach_the_hold(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    cli.main(ARGS + ["--camera-cache", "--point-settle", "0.05", "--setup-every-point"],
             microscope=scope, ask=lambda prompt: "scan")
    *check, scan = [kw for name, kw in scope.calls if name == "mdp_hold_begin"]
    assert scan["point_settle_s"] == 0.05 and scan["setup_once"] is False
    assert check[-1]["point_settle_s"] == 0.05        # the check runs as the scan will


def test_operator_stop_counts_presses_and_only_the_third_aborts():
    said = []
    stop = cli.OperatorStop(say=said.append)
    assert stop() is False
    stop._handle(2, None)
    assert stop() is True and "finishing the pattern" in said[-1]
    stop._handle(2, None)
    assert "Still stopping" in said[-1]
    with pytest.raises(KeyboardInterrupt):
        stop._handle(2, None)


def test_operator_stop_restores_the_previous_handler():
    import signal

    before = signal.getsignal(signal.SIGINT)
    with cli.OperatorStop():
        assert signal.getsignal(signal.SIGINT) != before
    assert signal.getsignal(signal.SIGINT) == before


def test_the_deposit_question_names_the_progress_and_defaults_to_no():
    prompts = []
    decide = cli._ask_to_deposit(lambda p: prompts.append(p) or "", {"done": 80, "total": 900})
    assert decide(None) is False and "80/900" in prompts[0]
    assert cli._ask_to_deposit(lambda p: "y", {"done": 3, "total": 10})(None) is True


@pytest.mark.parametrize("progress", [{}, {"done": 0, "total": 400}])
def test_a_run_that_took_no_pattern_is_not_deposited_and_nobody_is_asked(progress, capsys):
    # 2026-12-10: a failed targeting check asked "Deposit it?" for a run with no data.
    asked = []
    assert cli._ask_to_deposit(lambda p: asked.append(p) or "y", progress)(None) is False
    assert not asked and "Nothing was acquired" in capsys.readouterr().out


def test_the_exposure_is_given_in_camera_steps_and_shown_as_steps():
    # TVCAM_B (SkySight): multiples of 1/58 s; 0.01 s exposed 51.7 ms on 2026-12-10.
    args = cli.build_parser().parse_args(ARGS)
    assert args.exposure == pytest.approx(3 / 58)
    assert "TVCAM_B 3/58 s (51.7 ms) each" in cli.plan_text(args)
    assert cli._exposure("0.0517") == pytest.approx(0.0517)
    bad = list(ARGS)
    bad[bad.index("--exposure") + 1] = "three"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(bad)


@pytest.mark.parametrize("exposure", ["0.01", "0.05", "0.1", "1/100"])
def test_an_exposure_off_a_camera_step_is_refused_before_the_plan(exposure, capsys):
    argv = list(ARGS)
    argv[argv.index("--exposure") + 1] = exposure
    assert cli.main(argv, microscope=_scope(), ask=lambda p: "scan") == 2
    out = capsys.readouterr().out
    assert out.startswith("refused: exposure") and "/58" in out and "LUT 4D-STEM" not in out


def test_the_size_limit_is_set_on_the_command_line_and_shown_in_the_plan(capsys):
    args = cli.build_parser().parse_args(ARGS + ["--max-gb", "12"])
    assert args.max_gb == 12.0
    assert "exceed 12 GB (--max-gb)" in cli.plan_text(args)
    assert cli.build_parser().parse_args(ARGS).max_gb == 4.0


def test_a_scan_over_the_size_limit_is_refused_after_the_first_pattern(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    with pytest.raises(ValueError, match="raise the limit \\(--max-gb\\)"):
        cli.main(ARGS + ["--max-gb", "1e-9"], microscope=scope, ask=lambda prompt: "scan")
    # The default camera is per point (2026-12-22): no check, then one pattern.
    assert [n for n, _ in scope.calls].count("acquire_ed_at") == 1


def test_the_plan_says_how_the_beam_is_placed(capsys):
    cli.main(ARGS, microscope=_scope(), ask=lambda prompt: "no")
    assert "lookup table per point" in capsys.readouterr().out
    cli.main(ARGS + ["--lut-offset"], microscope=_scope(), ask=lambda prompt: "no")
    assert "centre table once, LUT offset per point" in capsys.readouterr().out


def test_lut_offset_reaches_the_hold(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    cli.main(ARGS + ["--lut-offset"], microscope=scope, ask=lambda prompt: "scan")
    holds = [kw for name, kw in scope.calls if name == "mdp_hold_begin"]
    assert holds and all(h["lut_offset_stepping"] is True for h in holds)


def test_lut_offset_without_a_hold_is_refused(capsys):
    scope = _scope()
    assert cli.main(ARGS + ["--lut-offset", "--no-mdp-hold", "--no-camera-cache"],
                    microscope=scope, ask=lambda prompt: "scan") == 2
    assert "--lut-offset" in capsys.readouterr().out and scope.calls == []


def test_discard_frames_defaults_to_auto_and_accepts_a_number():
    from nimbus.tools import lut_4dstem as cli

    parser = cli.build_parser()
    base = ["--sample-id", "fkf-au-20261119-01", "--exposure", "3/58"]
    assert parser.parse_args(base).discard_frames == "auto"
    assert parser.parse_args(base + ["--discard-frames", "AUTO"]).discard_frames == "auto"
    assert parser.parse_args(base + ["--discard-frames", "0"]).discard_frames == 0
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--discard-frames", "some"])


def test_the_plan_says_nimbus_chooses_the_discards(capsys):
    from nimbus.tools import lut_4dstem as cli

    cli.main(ARGS + ["--camera-cache"], microscope=_scope(), ask=lambda prompt: "no")
    assert "5 frame(s), checked by the carry-over check (auto)" in capsys.readouterr().out
    cli.main(ARGS + ["--no-camera-cache", "--camera-live"], microscope=_scope(),
             ask=lambda prompt: "no")
    assert "0-2 frame(s), chosen by the carry-over check (auto)" in capsys.readouterr().out


# --- the per-point camera through SightX (2026-12-22) ---------------------------------


def test_the_per_point_camera_is_sightx_unless_asked_and_the_plan_says_so(capsys):
    assert cli.build_parser().parse_args(ARGS).snapshot_camera == "sightx"
    cli.main(ARGS + ["--no-camera-cache"], microscope=_scope(), ask=lambda prompt: "no")
    assert "picture through SightX" in capsys.readouterr().out
    cli.main(ARGS + ["--no-camera-cache", "--snapshot-camera", "detectorext"],
             microscope=_scope(), ask=lambda prompt: "no")
    assert "picture through detectorext" in capsys.readouterr().out


def test_a_sightx_picture_without_a_hold_is_refused_before_anything_moves(capsys):
    scope = _scope()
    assert cli.main(ARGS + ["--no-camera-cache", "--no-mdp-hold"], microscope=scope,
                    ask=lambda prompt: "scan") == 2
    assert "--snapshot-camera detectorext" in capsys.readouterr().out and scope.calls == []


def test_the_per_point_sightx_camera_reaches_the_hold(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    assert cli.main(ARGS + ["--no-camera-cache"], microscope=scope,
                    ask=lambda prompt: "scan") == 0
    (hold,) = [kw for name, kw in scope.calls if name == "mdp_hold_begin"]
    assert hold["snapshot_camera"] == "sightx" and not hold["camera_live"]


def test_the_default_camera_is_per_point_through_sightx(capsys):
    # User decision 2026-12-22: the cache's faint halo at 5 discards stayed in the
    # descan-corrected average; per point it did not.
    args = cli.build_parser().parse_args(ARGS)
    assert args.camera_cache is False and args.snapshot_camera == "sightx"
    cli.main(ARGS, microscope=_scope(), ask=lambda prompt: "no")
    assert "started and stopped per point, picture through SightX" in capsys.readouterr().out

