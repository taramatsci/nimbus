"""Image measurements for the quasi-parallel alignment.

Every measurement is checked twice: against a synthetic frame whose answer is
known, and against **pure noise, which must come back unconfident**. A test
that only checks the first half proves nothing -- on the F200 a correlation
self-test once scored 1.0000 on noise.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from nimbus.processing.probe_metrics import (
    convergence_semi_angle,
    electron_wavelength_m,
    locate_spot,
    measure_core_in_halo,
    measure_disc,
    noise_sigma,
    sharpness,
    through_focus_shift,
)

RNG = np.random.default_rng(20261109)


def _gaussian(shape=(256, 256), x=100.3, y=140.7, sx=4.0, sy=4.0, angle=0.0,
              peak=2000.0, background=100.0):
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(float)
    dx, dy = xx - x, yy - y
    c, s = math.cos(angle), math.sin(angle)
    u, v = c * dx + s * dy, -s * dx + c * dy
    return background + peak * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))


def _counts(expected):
    return RNG.poisson(expected).astype(np.uint16)


def _noise(shape=(256, 256), level=100.0):
    return _counts(np.full(shape, level))


# --- noise estimate -------------------------------------------------------------


def test_noise_estimate_matches_the_poisson_sigma():
    assert noise_sigma(_noise(level=400.0)) == pytest.approx(20.0, rel=0.08)


def test_noise_estimate_is_not_inflated_by_a_bright_probe():
    frame = _counts(_gaussian(peak=20000.0, background=400.0))
    assert noise_sigma(frame) == pytest.approx(20.0, rel=0.15)


# --- the probe ------------------------------------------------------------------


def test_a_round_probe_is_located_to_a_fraction_of_a_pixel():
    m = locate_spot(_counts(_gaussian()))
    assert m.x == pytest.approx(100.3, abs=0.15)
    assert m.y == pytest.approx(140.7, abs=0.15)
    assert m.sigma_major == pytest.approx(4.0, rel=0.1)
    assert m.ellipticity < 0.08
    assert m.confidence == pytest.approx(1.0)
    assert m.reasons == ()


def test_an_elliptical_probe_reports_its_ellipticity_and_axis():
    """From CM ~6000 the beam turns elliptical; the CL stig drives this to 0."""
    m = locate_spot(_counts(_gaussian(sx=6.0, sy=3.0, angle=math.radians(30))))
    assert m.ellipticity == pytest.approx(0.5, abs=0.06)
    assert math.degrees(m.angle_rad) == pytest.approx(30.0, abs=3.0)


def test_pure_noise_is_not_a_probe():
    m = locate_spot(_noise())
    assert m.confidence < 0.1
    assert m.reasons


def test_a_faint_probe_is_found_but_trusted_less():
    m = locate_spot(_counts(_gaussian(peak=35.0)))
    assert 0.0 < m.confidence < 1.0
    assert m.x == pytest.approx(100.3, abs=1.5)


def test_a_weak_probe_says_its_size_is_underestimated():
    """At 6 sigma per pixel the 3-sigma cut drops the tails: centre right, size small."""
    m = locate_spot(_counts(_gaussian(peak=60.0)))
    assert m.x == pytest.approx(100.3, abs=0.5)
    assert m.sigma_major < 4.0
    assert any("underestimated" in r for r in m.reasons)


def test_a_probe_cut_off_by_the_frame_edge_is_flagged():
    m = locate_spot(_counts(_gaussian(x=3.0, y=128.0)))
    assert m.confidence < 0.5
    assert any("edge" in r for r in m.reasons)


def test_a_saturated_probe_keeps_its_centre_but_loses_trust_in_its_size():
    frame = np.minimum(_gaussian(peak=200000.0), 65535).astype(np.uint16)
    m = locate_spot(frame)
    assert m.saturated_fraction > 0
    assert m.x == pytest.approx(100.3, abs=0.2)
    assert m.confidence <= 0.5
    assert any("saturated" in r for r in m.reasons)


def test_a_frame_too_small_is_refused():
    with pytest.raises(ValueError):
        locate_spot(np.zeros((3, 3)))


# --- through focus ----------------------------------------------------------------


def test_a_probe_that_grows_in_place_does_not_move():
    """Aligned: going through focus changes the size, not the position."""
    a = _counts(_gaussian(sx=3.0, sy=3.0))
    b = _counts(_gaussian(sx=9.0, sy=9.0, peak=2000.0 / 9))
    m = through_focus_shift(a, b)
    assert m.magnitude < 0.5
    assert m.size_ratio == pytest.approx(3.0, rel=0.15)
    assert m.confidence > 0.5


def test_a_probe_that_moves_through_focus_is_measured():
    """Misaligned, or an off-centre aperture when OLf is rocked (SOP 6.6)."""
    a = _counts(_gaussian(x=100.0, y=140.0))
    b = _counts(_gaussian(x=106.0, y=132.0))
    m = through_focus_shift(a, b)
    assert m.dx == pytest.approx(6.0, abs=0.2)
    assert m.dy == pytest.approx(-8.0, abs=0.2)
    assert m.magnitude == pytest.approx(10.0, abs=0.3)


def test_a_shift_involving_a_noise_frame_is_not_trusted():
    m = through_focus_shift(_counts(_gaussian()), _noise())
    assert m.confidence < 0.1


# --- the transmitted disc -------------------------------------------------------------


def _disc(shape=(256, 256), x=120.4, y=130.6, radius=15.0, height=3000.0, background=50.0):
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(float)
    r = np.hypot(xx - x, yy - y)
    # A slightly soft edge, as a real disc has.
    return background + height / (1.0 + np.exp((r - radius) / 0.7))


def test_the_transmitted_disc_is_centred_and_sized():
    m = measure_disc(_counts(_disc()))
    assert m.x == pytest.approx(120.4, abs=0.2)
    assert m.y == pytest.approx(130.6, abs=0.2)
    assert m.diameter_px == pytest.approx(30.0, rel=0.05)
    assert m.confidence == pytest.approx(1.0)


def test_noise_has_no_disc():
    m = measure_disc(_noise())
    assert m.confidence < 0.1


# --- sharpness ----------------------------------------------------------------------


def _scene(blur_px):
    """Bright particles on a dim support, blurred by a Gaussian probe."""
    rng = np.random.default_rng(7)
    scene = np.full((200, 200), 200.0)
    for _ in range(25):
        r, c = rng.integers(10, 190, size=2)
        scene[r - 3 : r + 4, c - 3 : c + 4] = 2000.0
    if blur_px > 0:
        k = np.exp(-0.5 * (np.arange(-12, 13) / blur_px) ** 2)
        k /= k.sum()
        scene = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, scene)
        scene = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, scene)
    return _counts(scene)


def test_a_sharper_frame_scores_higher():
    """Focusing with CL3 maximises this (SOP 6.7)."""
    scores = [sharpness(_scene(b)).gradient_energy for b in (0.5, 1.5, 3.0, 6.0)]
    assert scores == sorted(scores, reverse=True)
    assert sharpness(_scene(0.5)).confidence > 0.9


def test_pure_noise_has_no_sharpness():
    m = sharpness(_noise(level=200.0))
    assert m.confidence < 0.1
    assert m.gradient_energy < 0.05 * sharpness(_scene(0.5)).gradient_energy


# --- convergence angle --------------------------------------------------------------


def test_wavelength_at_200_kv():
    assert electron_wavelength_m(200e3) == pytest.approx(2.508e-12, rel=1e-3)


def test_convergence_semi_angle_for_au_111():
    """X/Y = 0.1 with Au 111 at 200 kV: about 0.53 mrad, under the 1 mrad target."""
    alpha = convergence_semi_angle(10.0, 100.0, 0.2355e-9, 200e3)
    assert alpha == pytest.approx(0.1 * 2.508e-12 / (2 * 0.2355e-9), rel=1e-3)
    assert alpha == pytest.approx(5.33e-4, rel=1e-2)


def test_convergence_angle_refuses_nonsense_geometry():
    with pytest.raises(ValueError):
        convergence_semi_angle(10.0, 0.0, 0.2355e-9)


# --- noise, over many draws ------------------------------------------------------


@pytest.mark.parametrize("level", [1, 5, 20, 100, 1000])
def test_noise_stays_unconfident_across_draws_and_count_levels(level):
    """One noise frame proves little; the module docstring promises these bounds."""
    spot, sharp = [], []
    for seed in range(60):
        frame = np.random.default_rng(seed).poisson(level, size=(256, 256)).astype(np.uint16)
        spot.append(locate_spot(frame).confidence)
        sharp.append(sharpness(frame).confidence)
    assert max(spot) < 0.05
    assert max(sharp) < 0.35
    assert float(np.median(sharp)) < 0.1


@pytest.mark.parametrize("level", [2, 20, 1000])
def test_the_noise_estimate_is_unbiased_at_low_counts(level):
    est = [noise_sigma(np.random.default_rng(s).poisson(level, size=(256, 256))) for s in range(40)]
    assert float(np.mean(est)) == pytest.approx(math.sqrt(level), rel=0.04)


# --- full scale of a camera that reads out fewer bits than its words (2026-11-20) ----


def test_a_12_bit_frame_in_uint16_saturates_at_4095():
    from nimbus.processing.probe_metrics import infer_full_scale, locate_spot

    image = np.full((64, 64), 20, dtype=np.uint16)
    yy, xx = np.mgrid[0:64, 0:64]
    probe = 9000 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 2.0 ** 2))
    image = np.minimum(image + probe, 4095).astype(np.uint16)   # clipped like the F200
    assert infer_full_scale(image) == 4095
    assert locate_spot(image).saturated_fraction > 0


def test_an_unclipped_16_bit_frame_keeps_its_dtype_scale():
    from nimbus.processing.probe_metrics import infer_full_scale

    image = np.zeros((8, 8), dtype=np.uint16)
    image[0, 0] = 30000
    assert infer_full_scale(image) == 65535
    image[0, 0] = 4000                    # below 12-bit full scale: judged at 4095
    assert infer_full_scale(image) == 4095
    assert infer_full_scale(image.astype(float)) is None


# --- the bright spot in its halo (the F200 operator's tilt criterion, 2026-12-07) ---


def _spot_in_halo(offset=(0.0, 0.0), *, shape=(512, 512), halo_r=60.0, halo=400.0,
                  spot_r=10.0, full=4095, background=100.0):
    """A saturated spot inside a faint uniform halo, the spot ``offset`` from the halo centre."""
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(float)
    hx, hy = cols / 2.0, rows / 2.0
    sx, sy = hx + offset[0], hy + offset[1]
    img = background + halo * (np.hypot(xx - hx, yy - hy) <= halo_r)
    img = img + 10 * full * (np.hypot(xx - sx, yy - sy) <= spot_r)
    return np.minimum(RNG.poisson(img), full).astype(np.uint16)


def test_a_spot_centred_in_its_halo_reads_no_offset():
    m = measure_core_in_halo(_spot_in_halo())
    assert m.confidence >= 0.5 and m.core_saturated
    assert math.hypot(*m.offset) < 1.0
    assert abs(m.halo_width_px - 120) < 6


def _defocused_disc(*, shape=(512, 512), radius=120.0, rim=6.0, inside=300.0, full=4095,
                    background=100.0):
    """A defocused disc with a saturated rim: what the F200 showed at OLf -0x1000, CM 1000."""
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(float)
    r = np.hypot(xx - cols / 2.0, yy - rows / 2.0)
    img = background + inside * (r <= radius) + 10 * full * ((r <= radius) & (r > radius - rim))
    return np.minimum(RNG.poisson(img), full).astype(np.uint16)


def test_the_saturated_rim_of_a_defocused_disc_is_not_a_spot():
    """2026-12-08: the rim's centroid sat in the disc's middle and passed as a
    centred spot, so a tilted beam read 'no tilt'."""
    m = measure_core_in_halo(_defocused_disc())
    assert m.core_fill < 0.5
    assert m.confidence < 0.5
    assert any("ring" in r for r in m.reasons)


def test_a_real_spot_fills_its_own_disc():
    m = measure_core_in_halo(_spot_in_halo((25.0, -10.0)))
    assert m.core_fill > 0.8


def test_a_spot_off_its_halo_centre_reads_the_offset():
    m = measure_core_in_halo(_spot_in_halo((25.0, -10.0)))
    assert m.confidence >= 0.5
    # The halo centre is its outline's, not pulled by the spot: the measured
    # offset is the true one, within a pixel or two.
    assert abs(m.offset[0] - 25.0) < 2.0 and abs(m.offset[1] + 10.0) < 2.0
    assert math.hypot(*m.offset) > 0.1 * m.halo_width_px


def test_a_plain_spot_with_no_halo_is_not_judged():
    m = measure_core_in_halo(_counts(_gaussian(sx=6.0, sy=6.0)))
    assert m.confidence < 0.5
    assert m.core_confidence >= 0.5            # the spot itself is still found
    assert any("no halo" in r for r in m.reasons)


def test_noise_has_no_spot_and_no_halo():
    m = measure_core_in_halo(RNG.poisson(100.0, size=(256, 256)).astype(np.uint16))
    assert m.confidence < 0.5 and m.core_confidence < 0.5
