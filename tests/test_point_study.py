"""point_study: who it refuses, and what an aborted queue leaves behind.

The queue is unattended by design, so the two things it must never do are aim
somewhere other than where it says and take an operator's abort as a
suggestion. Both are checked against the archive, not only the return value.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.experiments.point_study import run_point_study
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.types import EDSSpectrum, HAADFFrame
from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

pytest.importorskip("zarr", reason="the working store needs zarr>=3")
pytest.importorskip("h5py")

SAMPLE = "fkf-au-20260820-01"

POINTS = [(4, 20), (20, 4), (8, 12)]


class _ExternalScanMicroscope(MockMicroscope):
    """A mock whose EDS positions through a separate controller.

    Records both routes. The metres one is inherited and still present — the
    real client has it too — so "nothing called it" is an assertion this fake
    can actually make rather than one guaranteed by an absent method.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.fraction_calls: list[dict] = []
        self.metres_calls: list[dict] = []

    def acquire_eds(self, beam_position, dwell, dispersion_index=None,
                    spot_size=None):
        self.metres_calls.append({"beam_position": beam_position})
        return super().acquire_eds(beam_position, dwell, dispersion_index,
                                   spot_size)

    def acquire_eds_with_survey(self, beam_fraction, dwell, dispersion_index=None,
                                spot_size=None, survey_shape=(512, 512),
                                survey_dwell=7e-6, collection_mode="Sweep",
                                sweep_count=1, dwell_time_raw=None):
        self.fraction_calls.append(
            {"fraction": beam_fraction, "survey_shape": survey_shape,
             "survey_dwell": survey_dwell}
        )
        rows, cols = survey_shape
        return (
            EDSSpectrum(counts=np.arange(64.0), dispersion_ev=0.0, offset_ev=0.0),
            HAADFFrame(
                # Marked, so an archived survey can be told apart from the one
                # the points were picked on. A per-point survey that reached
                # the archive would leave every point describing a different
                # image, and the two are the same shape.
                image=np.full((rows, cols), 7, dtype=np.int16),
                pixel_size_m=None,
                unit="m",
                rot90_k=0,
            ),
        )


FRACTIONS = [(-0.5, 0.25), (0.25, -0.5), (0.0, 0.75)]


def _mic():
    return MockMicroscope(rng=np.random.default_rng(0))


def _survey(microscope):
    return microscope.acquire_haadf(1e-6, (32, 32))


def test_an_external_scan_controller_without_fractions_is_refused(tmp_path):
    """1e-7 metres is a valid fraction meaning "centre", so every point would
    land within a pixel of the field centre and archive as if it had not.

    The path exists now, but only for a caller that supplies the fractions;
    a caller offering metres alone is still refused rather than reinterpreted.
    """
    with pytest.raises(ValueError) as excinfo:
        run_point_study(
            _ExternalScanMicroscope(rng=np.random.default_rng(0)),
            sample_id=SAMPLE, points_pixel=POINTS, shape=(32, 32),
            data_root=tmp_path,
        )

    message = str(excinfo.value)
    assert "points_fraction" in message, "must name the representation in use"
    assert "field centre" in message, "must say what would have gone wrong"
    assert list(tmp_path.iterdir()) == [], "refused before the run directory"


def test_an_ordinary_instrument_still_takes_metres(tmp_path):
    microscope = _mic()
    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        survey=_survey(microscope), eds_dwell=0.001, data_root=tmp_path,
    )

    assert [p.point_index for p in result.points] == [0, 1, 2]
    assert result.aborted is False


def test_a_stop_between_points_keeps_what_was_collected(tmp_path):
    microscope = _mic()
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        survey=_survey(microscope), eds_dwell=0.001, data_root=tmp_path,
        should_stop=should_stop,
    )

    assert result.aborted is True
    assert [p.pixel_position for p in result.points] == POINTS[:1]

    run = next((tmp_path / SAMPLE).iterdir())
    assert (run / ARCHIVE_NAME).is_file()
    manifest = json.loads((run / MANIFEST_NAME).read_text())
    assert manifest["complete"] is False


def test_a_stop_before_the_first_point_still_archives_the_survey(tmp_path):
    microscope = _mic()
    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        survey=_survey(microscope), eds_dwell=0.001, data_root=tmp_path,
        should_stop=lambda: True,
    )

    assert result.aborted is True and result.points == []
    run = next((tmp_path / SAMPLE).iterdir())
    assert (run / ARCHIVE_NAME).is_file()
    assert json.loads((run / MANIFEST_NAME).read_text())["complete"] is False


def test_the_survey_dwell_is_recorded_only_when_the_survey_was_taken_here(
    tmp_path,
):
    microscope = _mic()
    supplied = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS[:1],
        survey=_survey(microscope), eds_dwell=0.001, data_root=tmp_path,
    )
    acquired = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS[:1],
        haadf_dwell=2e-5, shape=(32, 32), eds_dwell=0.001, data_root=tmp_path,
    )

    assert supplied.metadata["parameters"]["haadf_dwell_s"] is None
    assert acquired.metadata["parameters"]["haadf_dwell_s"] == 2e-5


# --- aiming by fraction, at the experiment ---------------------------------
#
# The relay-level versions of the order, per-point-survey and abort checks live
# in test_jeol_console_targeting.py, which drives the same path through the
# command handler. What is here is what only the experiment can answer: which
# survey it keeps, which route it declines to call, and what it does with
# fractions on an instrument that does not want them.


def _external():
    return _ExternalScanMicroscope(rng=np.random.default_rng(0))


def test_the_picked_survey_is_the_one_archived_not_the_per_point_ones(tmp_path):
    """Each point rasters its own survey, and none of them may replace the
    study's.

    The point list is a list of pixels *in one image*. Swapping in the survey
    that came back with the last spectrum would leave every point describing a
    different frame, and because the two are the same shape nothing downstream
    could tell. The per-point surveys here are filled with 7s; the picked one
    is not.
    """
    microscope = _external()
    picked = HAADFFrame(
        image=np.zeros((32, 32), dtype=np.int16), pixel_size_m=None,
        unit="m", rot90_k=0,
    )

    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        points_fraction=FRACTIONS, survey=picked, shape=(32, 32),
        eds_dwell=0.001, data_root=tmp_path,
    )

    assert result.survey is picked
    assert not (np.asarray(result.survey.image) == 7).any(), (
        "a per-point survey replaced the frame the points were picked on"
    )
    assert len(microscope.fraction_calls) == len(POINTS)


def test_the_metres_route_is_never_called_on_the_fraction_path(tmp_path):
    """The mis-aim, at the experiment.

    A metre offset is a valid fraction meaning "the centre", so a call that
    reached ``acquire_eds`` here would collect real spectra from the middle of
    the field and archive them under the picked pixels.
    """
    microscope = _external()
    run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        points_fraction=FRACTIONS, survey=_survey(_mic()), eds_dwell=0.001,
        data_root=tmp_path,
    )

    assert microscope.metres_calls == [], "aimed in metres on an MDP column"
    assert [c["fraction"] for c in microscope.fraction_calls] == FRACTIONS


def test_the_survey_dwell_sizes_every_per_point_raster(tmp_path):
    """The cost of the mechanism is the caller's to set: the controller will
    not collect without rastering first, so ``haadf_dwell`` is spent once per
    point rather than once per study."""
    microscope = _external()
    run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        points_fraction=FRACTIONS, survey=_survey(_mic()), haadf_dwell=2e-6,
        shape=(16, 16), eds_dwell=0.001, data_root=tmp_path,
    )

    assert [c["survey_dwell"] for c in microscope.fraction_calls] == [2e-6] * 3
    assert [c["survey_shape"] for c in microscope.fraction_calls] == [(16, 16)] * 3


def test_a_stop_between_points_still_trims_the_fraction_path(tmp_path):
    """The abort is not allowed to become a suggestion just because the aiming
    changed representation. Checked against the archive, not only the return
    value."""
    microscope = _external()
    calls = {"n": 0}

    def should_stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        points_fraction=FRACTIONS, survey=_survey(_mic()), eds_dwell=0.001,
        data_root=tmp_path, should_stop=should_stop,
    )

    assert result.aborted is True
    assert [p.pixel_position for p in result.points] == POINTS[:1]
    assert len(microscope.fraction_calls) == 1, "collected past the abort"
    run = next((tmp_path / SAMPLE).iterdir())
    assert json.loads((run / MANIFEST_NAME).read_text())["complete"] is False


def test_each_point_records_the_fraction_it_was_aimed_with(tmp_path):
    microscope = _external()
    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        points_fraction=FRACTIONS, survey=_survey(_mic()), eds_dwell=0.001,
        data_root=tmp_path,
    )

    assert [p.beam_fraction for p in result.points] == FRACTIONS


def test_fractions_are_ignored_entirely_on_a_metres_instrument(tmp_path):
    """Documented as ignored, so they must leave no trace.

    The companion computes the fraction for every instrument it drives — the
    click is the same click either way — so a metres run would otherwise gain
    a field, and every Themis archive would start carrying a number its
    acquisition never used.
    """
    microscope = _mic()
    result = run_point_study(
        microscope, sample_id=SAMPLE, points_pixel=POINTS,
        points_fraction=FRACTIONS, survey=_survey(microscope),
        eds_dwell=0.001, data_root=tmp_path,
    )

    assert [p.beam_fraction for p in result.points] == [None, None, None]


def test_a_fraction_for_every_point_or_none_at_all(tmp_path):
    """Two representations of one list. A length mismatch would archive one
    point under another's pixel, which is a caller bug worth naming rather
    than a value to quietly ignore."""
    with pytest.raises(ValueError) as excinfo:
        run_point_study(
            _external(), sample_id=SAMPLE, points_pixel=POINTS,
            points_fraction=FRACTIONS[:2], shape=(32, 32), eds_dwell=0.001,
            data_root=tmp_path,
        )

    assert "same points in two representations" in str(excinfo.value)
    assert list(tmp_path.iterdir()) == [], "refused before the run directory"
