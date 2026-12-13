"""Tests for the tomography tilt-series experiment.

Focus: reference-selection logic for the cross-correlation alignment.
Hardware behaviour (motion / acquisition) is mocked; what we're checking
is which frame gets passed into ``align_to_reference`` at each step.
"""

from __future__ import annotations

import numpy as np

from nimbus.experiments.tomography import run_tilt_series
from nimbus.microscopes.mock import MockMicroscope


def _patched_align(calls_log, ts_module):
    """Replace align_to_reference inside the tilt_series module with one
    that records (reference_frame) and returns a no-op AlignmentResult."""
    from nimbus.procedures.stage_alignment import AlignmentResult

    def fake_align(
        microscope,
        *,
        reference,
        dwell,
        shape,
        offset=(0.0, 0.0),
        tolerance_m=1e-8,
        max_corrections=3,
        upsample_factor=100,
        speed=None,
    ):
        # Take a fresh frame so we get a unique HAADFFrame for the result.
        target = microscope.acquire_haadf(dwell, shape, offset)
        calls_log.append(reference)
        return AlignmentResult(
            reference_frame=reference,
            final_frame=target,
            measured_shift_m=(0.0, 0.0),
            measured_shift_px=(0.0, 0.0),
            corrective_moves=0,
            residual_shift_m=(0.0, 0.0),
        )

    orig = ts_module.align_to_reference
    ts_module.align_to_reference = fake_align
    return orig


def test_tilt_series_uses_sliding_reference_by_default():
    """0° → 2° → 4° (no return-to-zero): every alignment uses the
    previous step's frame (sliding reference)."""
    from nimbus.experiments.tomography import tilt_series as ts_module

    calls: list = []
    orig = _patched_align(calls, ts_module)
    try:
        mic = MockMicroscope(rng=np.random.default_rng(0))
        result = run_tilt_series(
            mic,
            sample_id="fkf-test-20260808-01",
            tilt_steps_radians=np.deg2rad([0, 2, 2]).tolist(),
            shape=(32, 32),
            use_live_scan=False,
            settle_seconds=0,
            align=True,
        )
    finally:
        ts_module.align_to_reference = orig

    assert len(calls) == 2  # step 0 has no prev → no alignment
    # Step 1 (cum=2°) aligns against step 0's frame.
    assert calls[0] is result.acquisitions[0].haadf
    # Step 2 (cum=4°) aligns against step 1's (post-alignment) frame.
    assert calls[1] is result.acquisitions[1].haadf


def test_tilt_series_anchor_on_return_to_zero():
    """Schedule 0° → 2° → 4° → 0°. Step 3 (return to zero) must align
    against step 0's frame (the original zero), not step 2's frame."""
    from nimbus.experiments.tomography import tilt_series as ts_module

    calls: list = []
    orig = _patched_align(calls, ts_module)
    try:
        mic = MockMicroscope(rng=np.random.default_rng(0))
        result = run_tilt_series(
            mic,
            sample_id="fkf-test-20260808-01",
            tilt_steps_radians=np.deg2rad([0, 2, 2, -4]).tolist(),
            shape=(32, 32),
            use_live_scan=False,
            settle_seconds=0,
            align=True,
            anchor_to_initial_zero=True,
        )
    finally:
        ts_module.align_to_reference = orig

    step0_frame = result.acquisitions[0].haadf
    step1_frame = result.acquisitions[1].haadf

    assert len(calls) == 3
    # Step 1 (cum=2°): sliding ref = step 0
    assert calls[0] is step0_frame
    # Step 2 (cum=4°): sliding ref = step 1 (post-alignment)
    assert calls[1] is step1_frame
    # Step 3 (cum=0°): anchor = step 0 (NOT step 2)
    assert calls[2] is step0_frame


def test_tilt_series_anchor_disabled_uses_sliding_even_at_zero():
    """With anchor_to_initial_zero=False, the return-to-zero step uses
    the sliding reference like every other step."""
    from nimbus.experiments.tomography import tilt_series as ts_module

    calls: list = []
    orig = _patched_align(calls, ts_module)
    try:
        mic = MockMicroscope(rng=np.random.default_rng(0))
        result = run_tilt_series(
            mic,
            sample_id="fkf-test-20260808-01",
            tilt_steps_radians=np.deg2rad([0, 2, 2, -4]).tolist(),
            shape=(32, 32),
            use_live_scan=False,
            settle_seconds=0,
            align=True,
            anchor_to_initial_zero=False,
        )
    finally:
        ts_module.align_to_reference = orig

    step2_frame = result.acquisitions[2].haadf
    # Step 3 ref is step 2 (sliding), not step 0.
    assert calls[2] is step2_frame
    assert calls[2] is not result.acquisitions[0].haadf
