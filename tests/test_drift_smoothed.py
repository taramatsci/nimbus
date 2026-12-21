"""The drift confidence is judged on the smoothed overlap (F200, 2026-12-18 resume refusal)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nimbus.experiments.lut_4dstem.lut_4dstem import register_to_reference
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.processing.drift import ambiguity_warning, drift_record, measure_drift

PERIOD = 32


def _noisy_phantom(seed, drift_m=(0.0, 0.0), noise=1.4, shape=(200, 200)):
    """A sparse, non-periodic field under noise 1.4× its contrast: raw NCC ~0.34, like the
    12-18 20 µs surveys (0.31-0.38)."""
    rng = np.random.default_rng(seed)
    phantom = SpecimenPhantom()
    phantom.drift_m = drift_m
    image = phantom.haadf(shape, 1e-9, rng)
    return image + noise * image.std() * rng.standard_normal(image.shape)


def _grating(shift=(0, 0), seed=0, noise=1.4, n=192):
    """A lattice of squares (period PERIOD px) under noise, shifted by ``shift`` px."""
    rr, cc = np.mgrid[0:n, 0:n].astype(float)
    rr -= shift[0]
    cc -= shift[1]
    # A 2-D lattice of squares (a sum of row and column bars would give phase
    # correlation two separate 1-D peaks, not a 2-D one).
    image = ((np.cos(2 * np.pi * rr / PERIOD) > 0.3)
             & (np.cos(2 * np.pi * cc / PERIOD) > 0.3)).astype(float)
    return image + noise * image.std() * np.random.default_rng(seed).standard_normal(image.shape)


def test_a_noisy_survey_of_the_same_field_registers_although_its_raw_match_is_poor():
    for seed in range(10):
        d = measure_drift(_noisy_phantom(2 * seed), _noisy_phantom(2 * seed + 1, drift_m=(-4e-9, 6e-9)))
        assert (d.d_row, d.d_col) == pytest.approx((4.0, -6.0), abs=0.5), seed
        assert d.raw_confidence < 0.5 <= d.confidence, seed   # refused before 2026-12-20
        assert not d.ambiguous, seed


def test_two_unrelated_fields_still_do_not_register():
    d = measure_drift(_noisy_phantom(1), np.random.default_rng(9).standard_normal((200, 200)))
    assert d.confidence < 0.3
    assert any("match poorly" in r for r in d.reasons)
    assert not d.ambiguous                              # only a good match can be ambiguous


def _mod_period(v):
    return min(abs(v) % PERIOD, PERIOD - abs(v) % PERIOD)


def test_a_periodic_field_registers_to_the_lattice_and_is_flagged_ambiguous():
    """A perfect lattice cannot tell the true shift from one period off; the flag says so."""
    for seed in range(10):
        d = measure_drift(_grating(seed=2 * seed), _grating(shift=(5, -3), seed=2 * seed + 1))
        assert d.confidence >= 0.5 and d.ambiguous, seed
        # Within 1 px: a binary lattice under 1.4x noise limits the sub-pixel part
        # (median 0.6 px over 20 seeds); a smooth field is far more precise.
        assert _mod_period(d.d_row - 5) < 1.0 and _mod_period(d.d_col + 3) < 1.0, seed
        assert any(r.startswith("ambiguous") for r in d.reasons)
        warning = ambiguity_warning(d, "resume")
        assert warning.startswith("resume: registered at") and "one period away" in warning


def test_the_shift_is_precise_on_a_clean_field():
    """Low-passing the phase correlation sharpened it: 0.03 px median (was 0.14)."""
    for seed in range(5):
        d = measure_drift(_noisy_phantom(2 * seed, noise=0.0),
                          _noisy_phantom(2 * seed + 1, drift_m=(-4.3e-9, 7.6e-9), noise=0.0))
        assert np.hypot(d.d_row - 4.3, d.d_col + 7.6) < 0.1, seed


def test_a_non_periodic_field_is_not_ambiguous_and_gives_no_warning():
    d = measure_drift(_noisy_phantom(3, noise=0.5), _noisy_phantom(4, drift_m=(2e-9, 2e-9), noise=0.5))
    assert not d.ambiguous and ambiguity_warning(d, "resume") is None
    assert d.runner_up_confidence < d.confidence - 0.2


def test_the_record_is_json_and_names_the_method():
    record = drift_record(measure_drift(_grating(seed=1), _grating(shift=(2, 2), seed=2)))
    json.dumps(record)
    assert set(record) >= {"confidence", "confidence_method", "raw_confidence",
                           "runner_up_shift_px", "runner_up_confidence", "ambiguous", "reasons"}
    assert "smoothed by 2 px" in record["confidence_method"]


def test_registration_to_a_reference_records_and_warns_about_an_ambiguous_match(capsys):
    reference = SimpleNamespace(image=_grating(seed=1), pixel_size_m=7.8e-9, rot90_k=0)
    survey = SimpleNamespace(image=_grating(shift=(3, 4), seed=2), pixel_size_m=7.8e-9, rot90_k=0)
    registration = register_to_reference(reference, survey, 0.5)
    assert [_mod_period(registration["shift_px"][0] - 3),
            _mod_period(registration["shift_px"][1] - 4)] == pytest.approx([0, 0], abs=1.0)
    assert registration["ambiguous"] is True and registration["raw_confidence"] is not None
    assert "[WARN] the reference registration: registered at" in capsys.readouterr().out
