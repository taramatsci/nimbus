"""13c: an offset-free targeting check for LUT 4D-STEM (2026-12-01).

On 2026-11-26 a HAADF pedestal of ~12 000-20 000 made bright/dark <= 1.03 on
a field whose patterns plainly differed; lowering the offset gave 4.99. The
linear test fits a ladder of probed points against the survey, so neither the
offset nor the gain enters.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import (
    TargetingError,
    describe_targeting,
    grid_px,
    pick_targets,
    run_lut_4dstem,
    targeting_check,
)
from nimbus.experiments.lut_4dstem.lut_4dstem import _linear_fit
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.microscopes.types import HAADFFrame

PEDESTAL = 15_000.0


def _scope(pedestal=0.0):
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.haadf_point_pedestal = pedestal
    return scope


def _run(scope, tmp_path, **kwargs):
    args = dict(sample_id="fkf-au-20261201-01", scan_shape=(12, 12), ed_exposure=0.05,
                survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
                data_root=tmp_path, detector_settle_s=0.0)
    args.update(kwargs)
    return run_lut_4dstem(scope, **args)


def _targets(scope, n=6):
    survey = scope.acquire_haadf_mdp(dwell=1e-6, shape=(200, 200))
    rows, cols = grid_px((12, 12), None, np.asarray(survey.image).shape)
    return pick_targets(survey, rows, cols, n_points=n)


# --- the ladder -----------------------------------------------------------------------


def test_the_ladder_runs_from_dark_to_bright_at_distinct_points():
    # Since 2026-12-18 the ladder is drawn from the whole survey field
    # (tests/test_targeting_field_ladder.py); bright and dark stay grid points.
    targets = _targets(_scope())
    ladder = targets["ladder"]
    assert targets["dark"]["grid_index"] is not None
    assert len(ladder) >= 3
    assert len({tuple(p["survey_px"]) for p in ladder}) == len(ladder)
    values = [p["survey_value"] for p in ladder]
    assert values[0] == min(values) and values[-1] == max(values)


def test_a_flat_survey_still_gives_bright_and_dark():
    frame = HAADFFrame(image=np.full((64, 64), 500.0), pixel_size_m=1e-9, unit="counts")
    rows, cols = grid_px((8, 8), None, (64, 64))
    targets = pick_targets(frame, rows, cols)
    assert {"bright", "dark", "ladder"} <= set(targets)


def test_the_fit_ignores_offset_and_gain():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    slope, offset, r = _linear_fit(x, 7.0 * x + 20_000.0)
    assert slope == pytest.approx(7.0) and offset == pytest.approx(20_000.0)
    assert r == pytest.approx(1.0)
    assert _linear_fit(x, np.full(5, 3.0))[2] == 0.0          # no contrast: r 0


# --- the check -----------------------------------------------------------------------


def test_a_pedestal_defeats_the_ratio_but_not_the_ladder():
    scope = _scope(PEDESTAL)
    check = targeting_check(scope, _targets(scope), min_ratio=2.0, dwell=3e-5, samples=8)
    assert not check["ratio_passed"] and check["ratio"] < 2.0
    assert check["linear_passed"] and check["passed"] and check["r"] >= 0.9
    assert check["offset"] > 0.5 * PEDESTAL                 # the pedestal is measured


def test_the_ratio_test_can_still_be_chosen():
    scope = _scope(PEDESTAL)
    check = targeting_check(scope, _targets(scope), min_ratio=2.0, dwell=3e-5,
                            samples=8, test="ratio")
    assert not check["passed"] and check["linear_passed"]
    with pytest.raises(ValueError, match="targeting test"):
        targeting_check(scope, _targets(scope), min_ratio=2.0, dwell=3e-5, samples=8,
                        test="vibes")


def test_a_beam_landing_elsewhere_fails_the_ladder_even_with_a_pedestal():
    scope = _scope(PEDESTAL)
    targets = _targets(scope)
    scope.lut_targeting_offset_m = (500e-9, 500e-9)        # off the specimen
    check = targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5, samples=8)
    assert not check["linear_passed"] and not check["passed"]


def test_a_probe_with_the_haadf_out_fails_the_ladder():
    scope = _scope()
    targets = _targets(scope)
    scope.haadf_inserted = False                            # flat baseline + noise
    assert not targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5,
                               samples=8)["passed"]


def test_one_call_probes_bright_dark_and_the_ladder():
    scope = _scope()
    targets = _targets(scope)
    scope.calls.clear()
    targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5, samples=8)
    probes = [kw for name, kw in scope.calls if name == "acquire_signal_at"]
    assert len(probes) == 1
    assert len(probes[0]["positions"]) == 2 + len(targets["ladder"])


def test_old_targets_without_a_ladder_fall_back_to_the_ratio_pair():
    scope = _scope()
    targets = _targets(scope)
    del targets["ladder"]
    check = targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5, samples=8)
    assert not check["linear_passed"]          # two points cannot judge a line
    assert check["ratio_passed"]


def test_the_description_names_the_deciding_test_first():
    scope = _scope(PEDESTAL)
    check = targeting_check(scope, _targets(scope), min_ratio=2.0, dwell=3e-5, samples=8)
    text = describe_targeting(check)
    assert text.startswith("ladder r") and "for comparison, bright" in text
    assert describe_targeting({**check, "test": "ratio"}).startswith("bright")


# --- the scan ------------------------------------------------------------------------


def test_a_scan_on_a_pedestal_runs_and_archives_both_tests(tmp_path):
    result = _run(_scope(PEDESTAL), tmp_path)
    before = result.targeting_before
    assert before["passed"] and before["test"] == "linear"
    assert not before["ratio_passed"]
    assert result.targeting_after is not None and result.targeting_after["passed"]
    json.dumps(before)                                     # archivable as it is


def test_a_scan_on_a_pedestal_with_the_ratio_test_is_refused(tmp_path):
    scope = _scope(PEDESTAL)
    with pytest.raises(TargetingError, match=r"bright .*\(need 2\)"):
        _run(scope, tmp_path, targeting_test="ratio")
    assert "acquire_ed_at" not in [name for name, _ in scope.calls]


def test_a_wrong_mapping_is_still_refused(tmp_path):
    scope = _scope(PEDESTAL)
    scope.lut_targeting_offset_m = (500e-9, 500e-9)
    with pytest.raises(TargetingError, match="ladder r"):
        _run(scope, tmp_path)


@pytest.mark.parametrize("kwargs, match", [
    ({"targeting_test": "both"}, "targeting_test"),
    ({"min_targeting_r": 0.0}, "min_targeting_r"),
    ({"min_targeting_r": 1.5}, "min_targeting_r"),
])
def test_bad_targeting_settings_are_refused(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _run(_scope(), tmp_path, **kwargs)


def test_the_cli_offers_the_test_and_prints_it():
    from nimbus.tools.lut_4dstem import build_parser, plan_text

    args = build_parser().parse_args(["--sample-id", "au-test", "--exposure", "0.1"])
    # The bar is derived from the rungs probed unless given (2026-12-18).
    assert args.targeting_test == "linear" and args.min_targeting_r is None
    assert "offset-free" in plan_text(args) and "across the survey field" in plan_text(args)
    args = build_parser().parse_args(["--sample-id", "au-test", "--exposure", "0.1",
                                      "--targeting-test", "ratio"])
    assert "bright >= 2 x dark" in plan_text(args)


# --- a failed check keeps its evidence (2026-12-08) ---------------------------------
#
# The F200 failures said only "ladder r 0.51 ... bright 1834 / dark 2195": not
# which rung was off, nor the survey it was judged against, so the threshold
# could not be reviewed afterwards.


def test_a_failed_check_prints_every_rung_and_saves_the_readings(tmp_path, capsys):
    scope = _scope(PEDESTAL)
    scope.lut_targeting_offset_m = (500e-9, 500e-9)
    with pytest.raises(TargetingError, match="targeting_failed.json") as refused:
        _run(scope, tmp_path)

    printed = capsys.readouterr().out
    assert "targeting ladder" in printed
    saved = next(tmp_path.rglob("targeting_failed.json"))
    check = json.loads(saved.read_text())
    assert str(saved) in str(refused.value)
    assert not check["passed"]
    assert len(check["ladder"]) == len(check["ladder_signal"]) >= 3
    for point, reading in zip(check["ladder"], check["ladder_signal"]):
        assert f"{point['survey_value']:.0f}" in printed
        assert f"{reading:.0f}" in printed
    survey = np.load(saved.parent / "targeting_survey.npy")
    assert survey.ndim == 2


def test_a_passing_check_leaves_no_failure_file(tmp_path):
    _run(_scope(PEDESTAL), tmp_path)
    assert not list(tmp_path.rglob("targeting_failed.json"))
