"""Coarse cross-correlation pre-alignment of a tilt stack."""
from __future__ import annotations

import numpy as np
import pytest

_ndimage = pytest.importorskip("scipy.ndimage", reason="the `analysis` extra")
gaussian_filter, ndshift = _ndimage.gaussian_filter, _ndimage.shift

from nimbus.processing.tilt_stack import align_tilt_stack, save_aligned_stack


def _stack_with_drift(n=21, seed=0):
    rng = np.random.default_rng(seed)
    scene = gaussian_filter(rng.standard_normal((256, 256)), 2.0)
    true = np.cumsum(rng.normal(0, 3, size=(n, 2)), axis=0)
    true -= true[n // 2]
    imgs = [ndshift(scene, tuple(true[i]), order=1, mode="nearest") for i in range(n)]
    return imgs, true


def test_align_recovers_injected_drift_subpixel():
    n = 21
    imgs, true = _stack_with_drift(n)
    alphas = np.deg2rad(np.linspace(-60, 60, n))
    al = align_tilt_stack(imgs, alphas=alphas, pixel_size_m=1e-9, max_step_px=50)

    assert al.anchor_index == n // 2  # nearest zero tilt
    resid = al.cumulative_px + true
    resid -= resid[al.anchor_index]
    assert np.abs(resid).max() < 0.6  # sub-pixel
    assert al.cumulative_m is not None
    assert al.aligned.shape == (n, 256, 256)


def test_aligned_frames_match_anchor_better_than_raw():
    n = 15
    imgs, _ = _stack_with_drift(n, seed=2)
    al = align_tilt_stack(imgs, anchor=n // 2)
    ref = al.aligned[al.anchor_index]
    aligned_err = max(np.mean(np.abs(al.aligned[i] - ref)) for i in range(n))
    raw_err = max(np.mean(np.abs(imgs[i] - imgs[n // 2])) for i in range(n))
    assert aligned_err < 0.5 * raw_err


def test_max_step_px_zeroes_outlier(capsys):
    imgs, _ = _stack_with_drift(7, seed=1)
    # inject a wild jump in the middle
    imgs[4] = ndshift(imgs[4], (80, 0), order=1, mode="nearest")
    al = align_tilt_stack(imgs, anchor=0, max_step_px=30)
    out = capsys.readouterr().out
    assert "bad correlation" in out
    # the outlier step was zeroed, so its pairwise magnitude is ~0
    assert np.hypot(*al.pairwise_px[4]) < 1e-6


def test_save_aligned_stack_npy(tmp_path):
    imgs, _ = _stack_with_drift(5)
    al = align_tilt_stack(imgs, anchor=2)
    p = save_aligned_stack(al, str(tmp_path / "stack"), pixel_size_m=1e-9,
                           alphas_deg=[-60, -30, 0, 30, 60])
    assert p.endswith(".npy")
    loaded = np.load(p)
    assert loaded.shape == (5, 256, 256)
    csv = (tmp_path / "stack.shifts.csv").read_text()
    assert "cum_row_px" in csv and csv.count("\n") == 6  # header + 5 rows
