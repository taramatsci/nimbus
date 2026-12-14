"""The simulated beam behaves the way the F200 did on 2026-11-05 and -09.

Each test is one logged behaviour, checked by *measuring* the simulated camera
frame with ``probe_metrics`` -- the way a controller will -- rather than by
reading the model's internals.
"""

from __future__ import annotations

import math

import numpy as np

import pytest

from nimbus.microscopes.mock import MockMicroscope
from nimbus.processing.probe_metrics import locate_spot, measure_disc


def _align():
    scope = MockMicroscope()
    scope.select_function_mode("Alignment")
    return scope


def _probe(scope, exposure=0.01):
    return locate_spot(scope.acquire_beam_image(exposure)["image"])


def _ramp_lens(scope, name, target, step=0x0800):
    """Set a lens through FLC in steps, as the session would."""
    current = scope.get_optics_state()["lenses"][name]["value"]
    while current != target:
        current = current + max(-step, min(step, target - current))
        scope.set_lens_flc(name, current)


def _recentre(scope):
    """What the operator does after every CM step: BA1 back onto the axis."""
    want = scope.beam_model.centring_ba1(scope.get_optics_state())
    scope.set_deflector("BA1", round(want[0]), round(want[1]))


def test_at_the_presets_the_probe_is_centred_and_sharp():
    m = _probe(_align())
    assert m.confidence == pytest.approx(1.0)
    assert (m.x, m.y) == pytest.approx((127.5, 127.5), abs=0.1)
    assert m.sigma_major == pytest.approx(2.0, rel=0.1)


def test_beam_align_1_moves_the_probe_rotated_into_the_camera_frame():
    scope = _align()
    scope.set_deflector("BA1", 0x7800 + 0x100, 0x7EE0)
    m = _probe(scope)
    # 0x100 counts at 1/16 px per count = 16 px, rotated by 12 degrees.
    assert m.x - 127.5 == pytest.approx(16 * math.cos(math.radians(12)), abs=0.2)
    assert m.y - 127.5 == pytest.approx(16 * math.sin(math.radians(12)), abs=0.2)


def test_raising_cm_walks_the_probe_off_centre_and_ba1_brings_it_back():
    """2026-11-05: BA1 Y had to fall ~0x3A0 per 0x1000 of CM."""
    scope = _align()
    _ramp_lens(scope, "CM", 0x2000)
    _ramp_lens(scope, "CL3", round(scope.beam_model.cl3_focus(0x2000)))
    off = _probe(scope)
    assert math.hypot(off.x - 127.5, off.y - 127.5) > 20
    want = scope.beam_model.centring_ba1(scope.get_optics_state())
    scope.set_deflector("BA1", round(want[0]), round(want[1]))
    back = _probe(scope)
    assert (back.x, back.y) == pytest.approx((127.5, 127.5), abs=0.3)


def _stigmate(scope, cm):
    """The CL stig that cancels the model's astigmatism at ``cm``, set in steps."""
    model = scope.beam_model
    amount = max(0, cm - model.astig_onset_cm) * model.astig_per_cm
    theta = math.radians(2 * model.astig_angle_deg)
    fix = (round(model.ideal_cls[0] + amount * math.cos(theta) / model.astig_per_cls_count),
           round(model.ideal_cls[1] + amount * math.sin(theta) / model.astig_per_cls_count))
    x, y = scope.get_optics_state()["deflectors"]["CL_STIG"]
    while (x, y) != fix:
        x += max(-0x200, min(0x200, fix[0] - x))
        y += max(-0x200, min(0x200, fix[1] - y))
        scope.set_deflector("CL_STIG", x, y)


@pytest.mark.parametrize("cm, logged_cl3", [(0x0000, 0xB6C0), (0x3000, 0xA410), (0x8000, 0xA210)])
def test_best_focus_cl3_follows_cm_as_logged(cm, logged_cl3):
    scope = _align()
    _ramp_lens(scope, "CM", cm)
    _recentre(scope)
    _stigmate(scope, cm)   # as the operator did above CM ~6000 (2026-11-05)
    sizes = {}
    for cl3 in range(logged_cl3 - 0x400, logged_cl3 + 0x401, 0x100):
        _ramp_lens(scope, "CL3", cl3)
        p = _probe(scope, exposure=0.02)
        # Both axes: at CM 8000 the probe is astigmatic (the stigmator is at
        # its preset), round only at best focus, where noise biases the
        # major axis alone upwards.
        sizes[cl3] = p.sigma_major ** 2 + p.sigma_minor ** 2
    # The vertex of the size law, as the focus controller fits it: at CM 8000
    # the probe "barely grows" and single frames are too flat to rank.
    x = np.array(list(sizes)) - logged_cl3
    a, b, _ = np.polyfit(x, np.array(list(sizes.values())), 2)
    assert a > 0 and abs(-b / (2 * a)) < 0x80


def test_high_cm_gives_a_larger_probe_that_barely_grows_through_focus():
    """Lower convergence: the 10 um aperture at CM 8000 'barely grows'."""
    def size_and_growth(cm):
        scope = _align()
        _ramp_lens(scope, "CM", cm)
        _recentre(scope)
        focus = round(scope.beam_model.cl3_focus(cm))
        _ramp_lens(scope, "CL3", focus)
        focused = _probe(scope, 0.02).sigma_major
        _ramp_lens(scope, "CL3", focus + 0x400)
        return focused, _probe(scope, 0.02).sigma_major / focused

    low_size, low_growth = size_and_growth(0x0000)
    high_size, high_growth = size_and_growth(0x8000)
    assert high_size > 2 * low_size
    assert high_growth < low_growth


def test_above_cm_6000_the_probe_is_astigmatic_and_the_cl_stigmator_fixes_it():
    """Round at best focus, stretched one way above it and across below it."""
    scope = _align()
    _ramp_lens(scope, "CM", 0x7000)
    _recentre(scope)
    focus = round(scope.beam_model.cl3_focus(0x7000))

    def sides():
        out = []
        for cl3 in (focus + 0x400, focus - 0x400):
            _ramp_lens(scope, "CL3", cl3)
            out.append(_probe(scope, 0.02))
        _ramp_lens(scope, "CL3", focus)
        return out

    _ramp_lens(scope, "CL3", focus)
    assert _probe(scope, 0.02).ellipticity < 0.06          # circle of least confusion
    above, below = sides()
    assert above.ellipticity > 0.1 and below.ellipticity > 0.1
    turn = abs(math.remainder(above.angle_rad - below.angle_rad, math.pi))
    assert turn == pytest.approx(math.pi / 2, abs=0.2)      # the long axis swings 90 deg

    _stigmate(scope, 0x7000)
    above, below = sides()
    assert above.ellipticity < 0.06 and below.ellipticity < 0.06


def _shift_on_rocking(scope, lens, delta):
    base = scope.get_optics_state()["lenses"][lens]["value"]
    if lens == "OLf":
        scope.set_lens_for_test("OLf", base + delta)
    else:
        scope.set_lens_flc(lens, base + delta)
    a = _probe(scope, 0.02)
    if lens == "OLf":
        scope.set_lens_for_test("OLf", base - delta)
    else:
        scope.set_lens_flc(lens, base - delta)
    b = _probe(scope, 0.02)
    return math.hypot(a.x - b.x, a.y - b.y)


def test_a_tilt_error_moves_the_probe_through_olf_focus_but_not_cl3():
    """SOP 6.2 vs 6.6: tilt shows when OLf is rocked."""
    scope = _align()
    scope.set_deflector("BA2", 0x6A90 + 0x200, 0x854C)
    assert _shift_on_rocking(scope, "OLf", 0x100) > 5
    assert _shift_on_rocking(scope, "CL3", 0x100) < 0.5


def test_an_off_centre_aperture_moves_the_probe_through_olf_focus():
    """SOP 6.6 (operator, 2026-11-26): 'rock OLf, centre the CA'. CL3 focus
    no longer shows it: that was the 2026-11-05 reading, now replaced."""
    scope = _align()
    scope.beam_model.aperture_offset = (6.0, -4.0)
    assert _shift_on_rocking(scope, "OLf", 0x100) > 5
    assert _shift_on_rocking(scope, "CL3", 0x100) < 0.5


def test_aligned_and_centred_nothing_moves_through_focus():
    scope = _align()
    assert _shift_on_rocking(scope, "OLf", 0x100) < 0.5
    assert _shift_on_rocking(scope, "CL3", 0x100) < 0.5


def test_in_mag_pla_moves_the_disc_and_cm_shrinks_it():
    scope = MockMicroscope()
    scope.select_function_mode("MAG")
    d0 = measure_disc(scope.acquire_beam_image(0.1)["image"])
    assert (d0.x, d0.y) == pytest.approx((127.5, 127.5), abs=0.2)
    scope.set_deflector("PLA", 0x8010 + 0x40, 0x7FB0)
    moved = measure_disc(scope.acquire_beam_image(0.1)["image"])
    assert moved.x - d0.x == pytest.approx(8.0, abs=0.3)  # 0x40 at 1/8 px per count
    _ramp_lens(scope, "CM", 0x4000)
    smaller = measure_disc(scope.acquire_beam_image(0.5)["image"])
    assert smaller.diameter_px < 0.5 * d0.diameter_px


# --- anchored on the recorded alignment (2026-11-16) ------------------------------


def _kept(scope):
    """The quasi-parallel alignment left on the column, 2026-11-16."""
    for name, value in (("CL1", 0x67C0), ("CL2", 0x8515), ("CL3", 0xA419), ("CM", 0x4000)):
        scope.set_flc_for_test(name, value)
    scope.set_deflector("BA1", 0x7DD2, 0x74E0)
    scope.set_deflector("BA2", 0x6405, 0x83BC)
    return scope


def _detector_scope():
    from nimbus.microscopes.mock import DetectorMockMicroscope

    scope = DetectorMockMicroscope()
    scope.select_function_mode("Alignment")
    return scope


def test_the_kept_cm_4000_alignment_shows_a_centred_round_probe():
    scope = _kept(_detector_scope())
    truth = scope.beam_model.truth(scope.get_optics_state())
    centre = (scope.beam_model.frame - 1) / 2
    assert (truth["x"], truth["y"]) == pytest.approx((centre, centre), abs=0.5)
    assert truth["ellipticity"] < 0.01
    assert abs(truth["defocus"]) < 0.2         # A419 is focus with the small CA in


def test_the_recorded_ba2_is_tilt_free_at_cm_4000():
    scope = _kept(_detector_scope())
    model, optics = scope.beam_model, scope.get_optics_state()
    assert model.tilt_free_ba2(optics) == pytest.approx((0x6405, 0x83BC))


def test_every_recorded_cm_step_is_centred_at_the_logged_ba1():
    from nimbus.microscopes.probe_sim import BA1_CL1_67C0

    scope = _kept(_detector_scope())
    for cm, x, y in BA1_CL1_67C0[:5]:
        scope.set_flc_for_test("CM", cm)
        assert scope.beam_model.centring_ba1(scope.get_optics_state()) == pytest.approx((x, y))


def test_the_logged_cl1_step_moves_the_centring_ba1_by_the_logged_amount():
    scope = _kept(_detector_scope())
    model = scope.beam_model
    scope.set_flc_for_test("CM", 0x8000)
    at_67c0 = model.centring_ba1(scope.get_optics_state())
    scope.set_flc_for_test("CL1", 0x8000)
    at_8000 = model.centring_ba1(scope.get_optics_state())
    assert (at_8000[0] - at_67c0[0], at_8000[1] - at_67c0[1]) == pytest.approx((0x1D40, -0x2D30))


def test_the_preset_anchor_is_unchanged():
    scope = _detector_scope()
    optics = scope.get_optics_state()
    assert optics["lenses"]["CL1"]["value"] == 0xE000
    assert scope.beam_model.centring_ba1(optics) == pytest.approx((0x7800, 0x7EE0))


def test_after_the_alignment_pla_centres_the_disc_in_mag():
    scope = _kept(_detector_scope())
    scope.select_function_mode("MAG")
    scope.set_deflector("PLA", 0x7F86, 0x8039)
    truth = scope.beam_model.truth(scope.get_optics_state())
    centre = (scope.beam_model.frame - 1) / 2
    assert (truth["x"], truth["y"]) == pytest.approx((centre, centre), abs=0.5)
