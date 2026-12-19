"""The targeting ladder across the whole survey field, judged at a derived bar (2026-12-18).

On the F200 cross-grating eight ladders showed the beam landing within one
survey pixel of where it was sent, yet r >= 0.9 over 6 grid rungs failed 6 of
10 checks: a 4x4 grid at 30 nm spanned 11 survey pixels of gold texture. The ladder
now takes 16 flat points across the field, and the bar is the r a beam landing
somewhere unrelated reaches with probability <= 0.001.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem import grid_px, pick_targets, targeting_check, targeting_min_r
from nimbus.experiments.lut_4dstem.lut_4dstem import (
    _MIN_R_FOR_RUNGS,
    LADDER_MARGIN,
    LADDER_MIN_SEPARATION_PX,
    MIN_TARGETING_R,
    TARGETING_FALSE_PASS,
    TARGETING_POINTS,
    ladder_table,
)
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SHAPE = (200, 200)


def _scope():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _targets(scope, scan_shape=(4, 4), region=(90, 90, 12, 12)):
    survey = scope.acquire_haadf_mdp(dwell=1e-6, shape=SHAPE)
    rows, cols = grid_px(scan_shape, region, np.asarray(survey.image).shape)
    return survey, rows, cols, pick_targets(survey, rows, cols)


# --- the bar ------------------------------------------------------------------------------


def test_the_bar_table_is_students_t_at_the_declared_false_pass_rate():
    stats = pytest.importorskip("scipy.stats")
    for n, r in _MIN_R_FOR_RUNGS.items():
        t = stats.t.ppf(1 - TARGETING_FALSE_PASS, n - 2)
        assert r == pytest.approx(t / np.sqrt(t * t + n - 2), abs=1e-4), n


def test_the_bar_falls_with_more_rungs_and_is_strict_below_three():
    assert targeting_min_r(2) == 1.0
    bars = [targeting_min_r(n) for n in range(3, 21)]
    assert all(a > b for a, b in zip(bars, bars[1:]))
    assert MIN_TARGETING_R == targeting_min_r(TARGETING_POINTS) == pytest.approx(0.7114)
    assert targeting_min_r(40) == targeting_min_r(20)      # capped at the table's end


def test_an_unrelated_beam_passes_no_more_often_than_declared():
    rng = np.random.default_rng(0)
    n, trials = TARGETING_POINTS, 20_000
    x = rng.normal(size=(trials, n))
    y = rng.normal(size=(trials, n))
    xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    r = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    assert np.mean(r >= MIN_TARGETING_R) <= 2 * TARGETING_FALSE_PASS


# --- the ladder ----------------------------------------------------------------------------


def test_the_ladder_spans_the_field_not_the_grid():
    survey, rows, cols, targets = _targets(_scope())
    ladder = targets["ladder"]
    assert targets["ladder_source"] == "survey field"
    assert len(ladder) == TARGETING_POINTS
    px = np.array([p["survey_px"] for p in ladder])
    # Points well outside the 12-pixel grid region...
    assert np.ptp(px[:, 0]) > 50 and np.ptp(px[:, 1]) > 50
    # ...but inside the margin, and not one smoothed patch read twice.
    margin = LADDER_MARGIN * SHAPE[0]
    assert px.min() >= margin - 1 and px.max() <= SHAPE[0] - margin
    d = np.hypot(*(px[:, None, :] - px[None, :, :]).transpose(2, 0, 1))
    assert d[np.triu_indices(len(px), 1)].min() >= LADDER_MIN_SEPARATION_PX
    levels = [p["survey_value"] for p in ladder]
    assert levels == sorted(levels)
    # Wider than the grid's own range: the reason for the change.
    grid_span = targets["bright"]["survey_value"] - targets["dark"]["survey_value"]
    assert levels[-1] - levels[0] > grid_span
    # Bright and dark stay grid points: the carry-over check takes patterns there.
    assert targets["bright"]["grid_index"] is not None


def test_a_small_grid_passes_where_the_beam_lands_and_fails_where_it_does_not():
    scope = _scope()
    _, _, _, targets = _targets(scope)
    check = targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5, samples=8)
    assert check["passed"] and check["n_rungs"] == TARGETING_POINTS
    assert check["min_r"] == pytest.approx(MIN_TARGETING_R)
    assert check["min_r_source"].startswith("derived") and check["ladder_source"] == "survey field"
    scope.lut_targeting_offset_m = (500e-9, 500e-9)          # off the specimen
    assert not targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5,
                               samples=8)["linear_passed"]


def test_a_caller_set_bar_is_kept_and_said_so():
    scope = _scope()
    _, _, _, targets = _targets(scope)
    check = targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5, samples=8, min_r=0.95)
    assert check["min_r"] == 0.95 and check["min_r_source"] == "set by the caller"


def test_the_failed_ladder_table_names_survey_positions_and_the_bar():
    scope = _scope()
    _, _, _, targets = _targets(scope)
    check = {**targets, **targeting_check(scope, targets, min_ratio=2.0, dwell=3e-5,
                                          samples=8)}
    table = ladder_table(check)
    assert "survey px (" in table and f"over {TARGETING_POINTS} rungs" in table
