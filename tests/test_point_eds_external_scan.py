"""point_eds on an instrument whose EDS runs on its own scan controller.

On JEOL the MDP owns the beam for the whole EDS sequence: it rasters the survey
and positions within it. Taking a TEM-side HAADF alongside is two controllers
driving one beam, which is the state that hung an acquisition mid-session on
2026-08-19.

The dangerous part is not the fork, it is the **units**. The MDP addresses its
field as a fraction in [-1, 1]; a metre value like 1e-7 is a perfectly valid
fraction meaning "the centre". Passing metres by mistake would put every
spectrum in the middle of the field and archive it as if it came from the
requested position — silent, plausible, and undetectable afterwards.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.experiments.point_eds import run_point_eds
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.types import EDSSpectrum, HAADFFrame

pytest.importorskip("zarr", reason="the working store needs zarr>=3")
pytest.importorskip("h5py")

SAMPLE = "fkf-au-20260820-01"


class _ExternalScanMicroscope(MockMicroscope):
    """A mock whose EDS positions through a separate controller."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.eds_calls: list[dict] = []
        self.haadf_calls: list[dict] = []

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self.haadf_calls.append({"park_beam_at": park_beam_at})
        return super().acquire_haadf(dwell, shape, offset, park_beam_at)

    def acquire_eds_with_survey(self, beam_fraction, dwell, dispersion_index=None,
                                spot_size=None, survey_shape=(512, 512),
                                survey_dwell=7e-6, collection_mode="Sweep",
                                sweep_count=1, dwell_time_raw=None):
        self.eds_calls.append(
            {"fraction": beam_fraction, "dwell": dwell, "shape": survey_shape,
             "mode": collection_mode, "sweeps": sweep_count,
             "dwell_raw": dwell_time_raw}
        )
        rows, cols = survey_shape
        return (
            EDSSpectrum(counts=np.arange(64.0), dispersion_ev=0.0, offset_ev=0.0),
            HAADFFrame(
                image=np.zeros((rows, cols), dtype=np.int16),
                pixel_size_m=None,
                unit="m",
                rot90_k=0,
            ),
        )


def _mic():
    return _ExternalScanMicroscope(rng=np.random.default_rng(0))


def test_metres_alone_are_refused_rather_than_reinterpreted(tmp_path):
    """The failure this fork exists to prevent.

    1e-7 metres is a valid fraction meaning "centre", so nothing downstream
    could tell that the position had been silently replaced.
    """
    with pytest.raises(ValueError) as excinfo:
        run_point_eds(
            _mic(), sample_id=SAMPLE, beam_position_m=(1e-7, 2e-7),
            shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    message = str(excinfo.value)
    assert "beam_fraction" in message, "must name the parameter to use instead"
    assert "field centre" in message, "must say what would have gone wrong"


def test_the_fraction_reaches_the_instrument(tmp_path):
    microscope = _mic()
    run_point_eds(
        microscope, sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(-0.5, 0.25), shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    assert microscope.eds_calls[0]["fraction"] == (-0.5, 0.25)


def test_no_tem_raster_runs_alongside_the_external_controller(tmp_path):
    """Two controllers driving one beam is what hung the instrument."""
    microscope = _mic()
    run_point_eds(
        microscope, sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.5, 0.5), shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    assert microscope.haadf_calls == [], "took a TEM HAADF during an MDP session"


def test_the_survey_from_the_controller_is_what_gets_archived(tmp_path):
    """It is the image the spectrum's position refers to. Archiving a different
    one would leave the position meaningless."""
    import h5py

    from nimbus.runs.storage import ARCHIVE_NAME

    microscope = _mic()
    run_point_eds(
        microscope, sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.5, 0.5), shape=(64, 64), data_root=tmp_path, eds_dwell=1.0)

    assert microscope.eds_calls[0]["shape"] == (64, 64)

    run = next((tmp_path / SAMPLE).iterdir())
    frames = []
    with h5py.File(run / ARCHIVE_NAME, "r") as handle:
        handle.visititems(
            lambda _n, o: frames.append(o[...])
            if isinstance(o, h5py.Dataset) and len(getattr(o, "shape", ())) == 2
            else None
        )
    assert any(f.shape == (64, 64) for f in frames), "the survey was not archived"


def test_the_archive_says_which_controller_positioned_the_beam(tmp_path):
    """Recording both coordinates without saying which was acted on would leave
    a reader to guess, and on this path beam_position_m is not what the
    instrument used."""
    microscope = _mic()
    result = run_point_eds(
        microscope, sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.5, -0.5), shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    parameters = result.metadata["parameters"]
    assert parameters["beam_positioned_by"] == "external_scan_controller"
    assert parameters["beam_fraction"] == (0.5, -0.5)


def test_an_ordinary_instrument_still_takes_metres(tmp_path):
    """TFS and the plain mock are unaffected: one scan controller, metres."""
    microscope = MockMicroscope(rng=np.random.default_rng(0))
    result = run_point_eds(
        microscope, sample_id=SAMPLE, beam_position_m=(1e-7, 2e-7),
        shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    assert result.metadata["parameters"]["beam_positioned_by"] == "tem_raster"
    assert result.eds is not None


def test_the_collection_mode_reaches_the_instrument(tmp_path):
    """A point spectrum and a map want different timing, so the caller picks.

    Choosing here silently is how a map ends up with a point's timing.
    """
    microscope = _mic()
    run_point_eds(
        microscope, sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.0, 0.0), shape=(32, 32), data_root=tmp_path,
        eds_collection_mode="Endless", eds_sweep_count=7, eds_dwell_time_raw=10,
    )

    call = microscope.eds_calls[0]
    assert call["mode"] == "Endless"
    assert call["sweeps"] == 7
    assert call["dwell_raw"] == 10


def test_the_archive_records_how_long_it_collected_for(tmp_path):
    """Two spectra with the same counts and different modes are different
    measurements, and the counts cannot say which is which."""
    result = run_point_eds(
        _mic(), sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.0, 0.0), shape=(32, 32), data_root=tmp_path,
        eds_collection_mode="Sweep", eds_sweep_count=500, eds_dwell=1.0)

    parameters = result.metadata["parameters"]
    assert parameters["eds_collection_mode"] == "Sweep"
    assert parameters["eds_sweep_count"] == 500


def test_the_survey_is_written_as_a_preview(tmp_path):
    """"Is the frame black?" should not require opening HDF5.

    A black survey went unnoticed through several on-scope attempts precisely
    because there was nothing to look at without a reader.
    """
    run_point_eds(
        _mic(), sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.0, 0.0), shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    run = next((tmp_path / SAMPLE).iterdir())
    previews = list(run.glob("preview.*"))
    assert previews, f"no preview written; run holds {[p.name for p in run.iterdir()]}"


def test_a_preview_is_written_even_with_no_pixel_size(tmp_path):
    """The MDP survey has no calibration yet, and an uncalibrated image is
    still worth looking at — it just cannot carry a scale bar."""
    run_point_eds(
        _mic(), sample_id=SAMPLE, beam_position_m=(0.0, 0.0),
        beam_fraction=(0.0, 0.0), shape=(32, 32), data_root=tmp_path, eds_dwell=1.0)

    run = next((tmp_path / SAMPLE).iterdir())
    assert list(run.glob("preview.*"))
