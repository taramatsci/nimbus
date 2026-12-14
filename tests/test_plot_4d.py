"""``nimbus plot-4d``: the average pattern of a 4D-STEM archive."""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.tools import plot_4d


@pytest.fixture
def run_dir(tmp_path_factory):
    """Function-scoped ON PURPOSE: conftest's catalogue isolation is per test, and
    a module-scoped fixture runs before it -- this one deposited into the real
    Kadi on 2026-11-22 (blocked by the sandbox)."""
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    result = run_lut_4dstem(
        scope, sample_id="fkf-au-20261120-01", scan_shape=(4, 4), ed_exposure=0.05,
        survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
        data_root=tmp_path_factory.mktemp("data"), detector_settle_s=0.0)
    return result.directory


def test_the_command_is_registered():
    from nimbus.tools.__main__ import COMMANDS

    assert COMMANDS["plot-4d"][0] == "nimbus.tools.plot_4d"


def test_the_average_is_the_mean_of_the_taken_patterns(run_dir):
    import h5py

    d = plot_4d.average_pattern(run_dir)
    with h5py.File(run_dir / "acquisition.nxs", "r") as h:
        cube = h[f"{plot_4d.CUBE}/image_4d/real"][()]
    assert d["n"] == 16 and d["frame_shape"] == cube.shape[2:]
    assert np.allclose(d["mean"], cube.reshape(16, *cube.shape[2:]).mean(axis=0))
    assert d["survey"] is not None and d["vdf"].shape == (4, 4)


def test_an_unfinished_scan_averages_only_what_was_taken(run_dir, tmp_path):
    import shutil

    import h5py

    copy = tmp_path / "acquisition.nxs"
    shutil.copy(run_dir / "acquisition.nxs", copy)
    with h5py.File(copy, "r+") as h:
        done = h[f"{plot_4d.CUBE}/acquisition/points_done"]
        mask = np.array(done[()], dtype=bool)
        mask[2:, :] = False
        done[...] = mask
    assert plot_4d.average_pattern(copy)["n"] == 8


def test_the_colour_scale_is_capped_and_the_centre_can_be_masked():
    mean = np.ones((64, 64))
    mean[30:34, 30:34] = 1e6                  # the transmitted disc
    shown, vmin, vmax = plot_4d.display_range(mean, vmax_percentile=99.0)
    assert vmax < 1e6
    masked, _, _ = plot_4d.display_range(mean, mask_centre=5)
    assert np.isnan(masked[32, 32]) and not np.isnan(masked[0, 0])


def test_a_file_without_a_cube_is_refused(tmp_path):
    import h5py

    path = tmp_path / "acquisition.nxs"
    with h5py.File(path, "w") as h:
        h.create_group("entry")
    with pytest.raises(ValueError, match="no 4D-STEM cube"):
        plot_4d.average_pattern(path)


def test_the_plot_is_saved_beside_the_archive(run_dir):
    pytest.importorskip("matplotlib.pyplot")
    assert plot_4d.main([str(run_dir), "--no-show", "--mask-centre", "6"]) == 0
    assert (run_dir / "average_pattern.png").exists()
    assert (run_dir / "average_pattern.npy").exists()


# --- reciprocal axes (2026-11-22) ------------------------------------------------------


def _scan(tmp_path, *, calibrated):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.ed_calibrated = calibrated      # False: the F200 shape, inputs only
    return run_lut_4dstem(
        scope, sample_id="fkf-au-20261120-01", scan_shape=(4, 4), ed_exposure=0.05,
        survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
        data_root=tmp_path / "data", detector_settle_s=0.0).directory


def test_a_calibrated_scan_carries_its_scale_in_the_cube_axes(tmp_path):
    d = plot_4d.average_pattern(_scan(tmp_path, calibrated=True))
    assert d["archived_scale"] == pytest.approx(0.1)      # the mock's vendor scale
    assert plot_4d.resolve_scale(d) == (pytest.approx(0.1), "the archive's reciprocal axes")


def test_an_uncalibrated_scan_is_calibrated_at_read_from_the_lab_file(tmp_path, monkeypatch):
    from nimbus.metadata import ed_calibration as C

    monkeypatch.setenv("NIMBUS_ED_CALIBRATION_FILE", str(tmp_path / "ed.json"))
    C.reset_warning_state()
    d = plot_4d.average_pattern(_scan(tmp_path, calibrated=False))
    assert d["archived_scale"] is None
    # The mock names no camera: the reason says what to give.
    scale, why = plot_4d.resolve_scale(d)
    assert scale is None and "--camera" in why
    scale, why = plot_4d.resolve_scale(d, camera="TVCAM_B")
    assert scale is None and "no calibration on file" in why and "CM 0x0000" in why
    # Measured after the scan, keyed as the pattern was taken: it applies. The
    # CM is the event's lens_cm, which every archive records (the mock's is 0).
    C.write_calibration("TVCAM_B", 1500, binning=None, illumination="unknown", cm=0,
                        scale_inv_nm=0.0123, entered_value=0.0123, entered_unit="1/nm")
    scale, why = plot_4d.resolve_scale(d, camera="TVCAM_B")
    assert scale == pytest.approx(0.0123) and "applied at read" in why
    # Under another illumination it does not, nor at another CM.
    assert plot_4d.resolve_scale(d, camera="TVCAM_B", illumination="STEM")[0] is None
    with pytest.raises(ValueError, match="the archive says CM 0x0000"):
        plot_4d.resolve_scale(d, camera="TVCAM_B", cm="8000")
    # A scan whose archive records no CM at all: --cm supplies it.
    blind = {**d, "lens_cm": None}
    assert "does not record the CM" in plot_4d.resolve_scale(blind, camera="TVCAM_B")[1]
    assert plot_4d.resolve_scale(blind, camera="TVCAM_B", cm="0")[0] == pytest.approx(0.0123)


def test_scale_given_on_the_command_line_wins(run_dir):
    d = plot_4d.average_pattern(run_dir)
    assert plot_4d.resolve_scale(d, scale=0.02) == (0.02, "given on the command line")


def test_the_plot_uses_reciprocal_axes_and_rings(run_dir, capsys):
    pytest.importorskip("matplotlib.pyplot")
    assert plot_4d.main([str(run_dir), "--no-show", "--d-rings", "2.355,2.039"]) == 0
    assert "reciprocal scale: 0.1 nm^-1/px" in capsys.readouterr().out
