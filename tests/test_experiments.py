"""Smoke tests for the experiments layer — they're mostly orchestrators,
so we check that they call the microscope correctly and assemble results,
not the underlying acquisition correctness (that's the microscope's job)."""

from __future__ import annotations

import numpy as np

from nimbus.experiments.multi_modal_particle import run_particle_loop
from nimbus.experiments.point_eds import run_point_eds
from nimbus.microscopes.mock import MockMicroscope


def test_point_eds_returns_haadf_and_eds_by_default():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    result = run_point_eds(
        mic,
        sample_id="fkf-test-20260808-01",
        beam_position_m=(0.0, 0.0),
        shape=(32, 32),
        run_ed=False, eds_dwell=1.0)
    assert result.haadf is not None
    assert result.eds is not None
    assert result.ed is None
    assert result.beam_position_m == (0.0, 0.0)


def test_point_eds_skips_eds_when_disabled():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    result = run_point_eds(
        mic,
        sample_id="fkf-test-20260808-01",
        beam_position_m=(1e-7, -1e-7),
        shape=(32, 32),
        run_eds=False,
        run_ed=False,
    )
    assert result.haadf is not None
    assert result.eds is None
    assert result.ed is None


def test_survey_for_particles_then_run_loop_two_step():
    """Operator-review flow: survey → inspect → subset → loop. Verifies
    that ``run_particle_loop`` with a pre-computed survey + indices
    acquires only on the selected particles."""
    from nimbus.experiments.multi_modal_particle import (
        ParticleSurvey,
        survey_for_particles,
    )
    from nimbus.experiments.multi_modal_particle import particle_loop as pl
    from nimbus.processing import particle_finding as pf_module

    fake_blobs = [(10, 20, 3), (30, 40, 2), (50, 60, 4), (70, 80, 3)]

    class _FakeFinder:
        def __init__(self, image):
            pass
        def log_blob_detection(self, **kwargs):
            return fake_blobs

    orig_pf = pf_module.ParticleFinding
    orig_pl = pl.ParticleFinding
    pf_module.ParticleFinding = _FakeFinder  # type: ignore[misc]
    pl.ParticleFinding = _FakeFinder  # type: ignore[misc]
    try:
        mic = MockMicroscope(rng=np.random.default_rng(0))

        # Step 1: survey-only
        survey = survey_for_particles(mic, shape=(64, 64))
        assert isinstance(survey, ParticleSurvey)
        assert survey.particles_pixel == fake_blobs

        # Step 2: subset and loop
        result = run_particle_loop(
            mic,
            sample_id="fkf-test-20260808-01",
            survey=survey,
            particle_indices=[0, 2],   # only first and third blob
            run_eds=True,
            run_ed=False, eds_dwell=1.0)
        assert len(result.acquisitions) == 2
        assert result.acquisitions[0].pixel_position == (10, 20)
        assert result.acquisitions[1].pixel_position == (50, 60)
    finally:
        pf_module.ParticleFinding = orig_pf
        pl.ParticleFinding = orig_pl


def test_redetect_particles_does_not_call_microscope():
    """Re-tuning detection thresholds on an existing survey must not
    re-acquire (otherwise the operator-review pattern is wasteful)."""
    from nimbus.experiments.multi_modal_particle import (
        redetect_particles,
        survey_for_particles,
    )
    mic = MockMicroscope(rng=np.random.default_rng(0))
    survey = survey_for_particles(mic, shape=(32, 32), log_threshold=0.2)
    haadf_calls_before = sum(1 for n, _ in mic.calls if n == "acquire_haadf")
    new = redetect_particles(survey, log_threshold=0.05)
    haadf_calls_after = sum(1 for n, _ in mic.calls if n == "acquire_haadf")
    assert haadf_calls_after == haadf_calls_before
    # Image is preserved, params updated.
    assert new.survey is survey.survey
    assert new.detection_params["log_threshold"] == 0.05


def test_particle_loop_returns_one_acquisition_per_blob():
    """MockMicroscope's synthetic HAADF is noisy and won't have real blobs.
    We patch ParticleFinding to return a known list of (y, x, r) blobs."""
    from nimbus.processing import particle_finding as pf_module

    fake_blobs = [(10, 20, 3), (40, 50, 2)]

    class _FakeFinder:
        def __init__(self, image):
            pass
        def log_blob_detection(self, **kwargs):
            return fake_blobs

    orig = pf_module.ParticleFinding
    pf_module.ParticleFinding = _FakeFinder  # type: ignore[misc]
    # also patch the import target in the experiment module
    from nimbus.experiments.multi_modal_particle import particle_loop as pl
    orig_pl = pl.ParticleFinding
    pl.ParticleFinding = _FakeFinder  # type: ignore[misc]
    try:
        mic = MockMicroscope(rng=np.random.default_rng(0))
        result = run_particle_loop(
            mic,
            sample_id="fkf-test-20260808-01",
            shape=(64, 64),
            run_eds=True,
            run_ed=False, eds_dwell=1.0)
        assert len(result.acquisitions) == 2
        assert result.acquisitions[0].pixel_position == (10, 20)
        assert result.acquisitions[1].pixel_position == (40, 50)
    finally:
        pf_module.ParticleFinding = orig
        pl.ParticleFinding = orig_pl


def test_particle_loop_pixel_to_beam_position_centred():
    """Pixel→beam mapping in the un-rotated frame (rot90_k=0).

    Server convention: beam_x is row direction, beam_y is col direction —
    both measured from the image centre. This is the convention the
    original codebase actually used on the wire, even though the README
    and `action/haadf_ed_eds.py` had the *names* swapped."""
    from nimbus.experiments.multi_modal_particle.particle_loop import (
        _pixel_to_beam_position_m,
    )
    bx, by = _pixel_to_beam_position_m((256, 256), (512, 512), pixel_size_m=1e-9)
    assert bx == 0.0
    assert by == 0.0
    # Pixel 100 pixels DOWN of centre (row +100) → beam_x = +100 nm.
    bx, by = _pixel_to_beam_position_m((356, 256), (512, 512), pixel_size_m=1e-9)
    assert abs(bx - 100e-9) < 1e-15
    assert by == 0.0
    # Pixel 100 pixels RIGHT of centre (col +100) → beam_y = +100 nm.
    bx, by = _pixel_to_beam_position_m((256, 356), (512, 512), pixel_size_m=1e-9)
    assert bx == 0.0
    assert abs(by - 100e-9) < 1e-15


def test_particle_loop_pixel_to_beam_with_themis_rotation():
    """With HAADF_ROT90_K=1 (Themis), the same particle in the *displayed*
    image maps back to its un-rotated server coordinate.

    Sentinel: imagine a feature at un-rotated (row=200, col=300) in a 512²
    frame. The server convention puts that at beam_x = -56 nm,
    beam_y = +44 nm (centre is 256,256, pixel size 1 nm).
    After np.rot90(k=1) the same feature appears at post-rotation
    (row=N-1-300=211, col=200). Round-tripping through _pixel_to_beam_position_m
    with rot90_k=1 must recover (-56e-9, 44e-9)."""
    from nimbus.experiments.multi_modal_particle.particle_loop import (
        _pixel_to_beam_position_m,
    )
    bx, by = _pixel_to_beam_position_m(
        (211, 200), shape=(512, 512), pixel_size_m=1e-9, rot90_k=1
    )
    # Un-rotated (row=200, col=300):
    #   beam_x = (200 - 256) * 1e-9 = -56e-9
    #   beam_y = (300 - 256) * 1e-9 = +44e-9
    # rotated row = cols-1-col_orig = 511-300 = 211 → matches input row
    # rotated col = row_orig = 200 → matches input col
    assert abs(bx - (-56e-9)) < 1e-15
    assert abs(by - 44e-9) < 1e-15


def test_particle_loop_sends_a_fraction_where_the_eds_wants_one(tmp_path):
    """The bug this exists to prevent, on the instrument it exists on.

    ``acquire_eds`` takes metres on TFS and a fraction of the scan field on
    JEOL — the same signature, different units, because JEOL's EDS runs on a
    controller with no pixel calibration of its own. This loop sent metres to
    both.

    A particle at 1.6e-7 m read as a fraction of [-1, 1] is indistinguishable
    from zero, so every spectrum came from the centre of the field: ten
    particles, ten identical positions, and nothing to report a problem. Not
    one of the eighteen existing particle-loop tests caught it, because the
    mock does not care what units it is handed.
    """
    import numpy as np

    from nimbus.experiments.multi_modal_particle.particle_loop import (
        run_particle_loop,
    )
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.microscopes.types import EDSSpectrum

    class _ExternalScanMock(MockMicroscope):
        """A mock whose EDS is positioned in a normalised field, like JEOL's."""

        def acquire_eds_with_survey(self, beam_position, dwell, *a, **kw):
            return self.acquire_eds(beam_position, dwell), None

        def acquire_eds(self, beam_position, dwell, *a, **kw):
            self._record("acquire_eds", beam_position=beam_position, dwell=dwell)
            return EDSSpectrum(
                counts=np.zeros(64), dispersion_ev=10.0, offset_ev=0.0
            )

    from nimbus.experiments.multi_modal_particle import particle_loop as pl
    from nimbus.processing import particle_finding as pf_module

    # Blobs are stubbed the way the other particle tests stub them: the mock's
    # HAADF is noise, and this test is about the coordinate handed to the EDS,
    # not about whether a finder can see anything in synthetic data.
    blobs = [(10, 20, 3), (30, 90, 2), (100, 40, 4)]

    class _FakeFinder:
        def __init__(self, image):
            pass

        def log_blob_detection(self, **kwargs):
            return blobs

    original = pf_module.ParticleFinding, pl.ParticleFinding
    pf_module.ParticleFinding = _FakeFinder  # type: ignore[misc]
    pl.ParticleFinding = _FakeFinder  # type: ignore[misc]
    try:
        mic = _ExternalScanMock(rng=np.random.default_rng(0))
        run_particle_loop(
            mic, sample_id="fkf-au-20260808-01", shape=(128, 128),
            eds_dwell=1.0, data_root=tmp_path,
        )
    finally:
        pf_module.ParticleFinding, pl.ParticleFinding = original

    positions = [
        kw["beam_position"] for name, kw in mic.calls if name == "acquire_eds"
    ]
    assert positions, "no EDS was taken"

    for x, y in positions:
        # A fraction, not metres. Metres would be ~1e-7 and round to the
        # centre; a real fraction is O(0.1-1).
        assert abs(x) > 1e-3 or abs(y) > 1e-3, (
            f"beam position {(x, y)} is indistinguishable from the field "
            "centre — metres are being sent where a fraction is expected"
        )
        assert -1.0 <= x < 1.0 and -1.0 <= y < 1.0, f"{(x, y)} is not a fraction"

    # And with more than one particle they are not all the same place, which
    # is the visible symptom of the bug.
    if len(positions) > 1:
        assert len(set(positions)) == len(positions), (
            "every particle got the same beam position"
        )
