"""``nimbus check-points``: stalled and stale patterns of a 4D-STEM run (2026-11-30)."""

from __future__ import annotations

import shutil

import numpy as np

from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.tools import check_points


def _run(tmp_path, stall=None, stale=None):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.camera_stall_at = dict(stall or {})
    scope.stale_frame_at = set(stale or ())
    result = run_lut_4dstem(
        scope, sample_id="fkf-au-20261130-01", scan_shape=(4, 4), ed_exposure=0.05,
        survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
        data_root=tmp_path, detector_settle_s=0.0)
    return result.directory


def test_the_command_is_registered():
    from nimbus.tools.__main__ import COMMANDS

    assert COMMANDS["check-points"][0] == "nimbus.tools.check_points"


def test_a_clean_run_has_nothing_to_report(tmp_path):
    rep = check_points.point_report(_run(tmp_path))
    assert rep["stalled"] == [] and rep["identical_patterns"] == []
    assert rep["stall_source"] == "camera_stalled"
    assert "no stalled points" in check_points.format_report(rep)


def test_a_stalled_stale_point_is_called_stale(tmp_path):
    run = _run(tmp_path, stall={6: 30.0}, stale={6})
    rep = check_points.point_report(run)
    (p,) = rep["stalled"]
    assert p["seconds"] == 30.0 and p["verdict"].startswith("stale: identical to")
    assert len(rep["identical_patterns"]) == 1
    text = check_points.format_report(rep)
    assert "30.0 s" in text and "byte-identical patterns" in text


def test_a_stalled_fresh_point_is_called_consistent(tmp_path):
    rep = check_points.point_report(_run(tmp_path, stall={9: 30.0}))
    (p,) = rep["stalled"]
    assert "stale" not in p["verdict"] and "empty" not in p["verdict"]


def test_an_older_archive_falls_back_to_the_server_time(tmp_path):
    """Before 2026-11-30 there is no camera_stalled; seconds_server shows the stall."""
    import h5py

    from nimbus.tools.plot_4d import CUBE

    old = tmp_path / "old.nxs"
    shutil.copy(_run(tmp_path) / "acquisition.nxs", old)
    with h5py.File(old, "r+") as h:
        acq = h[f"{CUBE}/acquisition"]
        for name in ("camera_stalled", "seconds_camera"):
            del acq[name]
        server = np.asarray(acq["seconds_server"][()])
        server[2, 1] = 30.3
        del acq["seconds_server"]
        acq["seconds_server"] = server
    rep = check_points.point_report(old)
    assert rep["stall_source"].startswith("seconds_server >= 5.0")
    assert [p["point"] for p in rep["stalled"]] == [[2, 1]]


def test_main_prints_each_run(tmp_path, capsys):
    run = _run(tmp_path, stall={3: 30.0})
    assert check_points.main([str(run)]) == 0
    assert "scan index" in capsys.readouterr().out


def test_robust_z_measures_from_the_median_in_mad_sigma():
    ref = np.array([0.99, 0.995, 0.996, 0.997, 1.0])
    z = check_points._robust_z(np.array([0.996, 0.9]), ref)
    assert z[0] == 0.0 and z[1] < -5
    assert np.isnan(check_points._robust_z(np.array([1.0]), np.ones(5))).all()


def test_a_point_just_under_the_5th_percentile_is_not_unlike_its_neighbours(tmp_path):
    """2026-11-30: r 0.979 against a 5th percentile of 0.983 was flagged; it is normal spread."""
    rep = check_points.point_report(_run(tmp_path, stall={9: 30.0}))
    (p,) = rep["stalled"]
    assert "unlike" not in p["verdict"]
    assert p["r_neighbours_percentile"] is not None
    assert "sigma, above" in check_points.format_report(rep)


def test_a_stalled_pattern_unlike_its_neighbours_is_called_so(tmp_path):
    import h5py

    from nimbus.tools.plot_4d import CUBE

    run = _run(tmp_path, stall={9: 30.0})
    rep = check_points.point_report(run)
    r, c = rep["stalled"][0]["point"]
    with h5py.File(run / "acquisition.nxs", "r+") as h:
        cube = h[f"{CUBE}/image_4d/real"]
        frame = np.asarray(cube[r, c])
        noise = np.random.default_rng(0).permutation(frame.ravel()).reshape(frame.shape)
        cube[r, c] = noise                                   # same counts, no structure
    (p,) = check_points.point_report(run)["stalled"]
    assert "unlike its neighbours" in p["verdict"] and p["r_neighbours_sigma"] < -5


def test_a_run_without_a_cube_is_skipped_not_fatal(tmp_path, capsys):
    import h5py

    survey_only = tmp_path / "run-survey-only"
    survey_only.mkdir()
    with h5py.File(survey_only / "acquisition.nxs", "w") as h:
        h.create_group("entry")
    no_archive = tmp_path / "run-aborted"
    no_archive.mkdir()
    good = _run(tmp_path / "good")
    assert check_points.main([str(survey_only), str(no_archive), str(good)]) == 0
    out = capsys.readouterr().out
    assert "skipped, no 4D-STEM cube" in out and "skipped, no acquisition.nxs" in out
    assert "no stalled points" in out
    assert check_points.main([str(survey_only)]) == 1
