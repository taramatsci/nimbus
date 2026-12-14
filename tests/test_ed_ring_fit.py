"""Reciprocal scale from an Au pattern: ``processing.ed_ring_fit`` and ``ed-calibration fit``."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from nimbus.processing.ed_ring_fit import (
    AU_LATTICE_NM,
    fcc_reflections,
    fit_reciprocal_scale,
    nominal_scale_inv_nm,
)

TRUE_SCALE = 0.0172          # nm^-1 per pixel, ~12 % off the F200's nominal at 120 mm
CENTRE = (520.4, 507.7)
N = 1024


def _blank(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((N, N)).astype(float)
    img = rng.poisson(5, (N, N)).astype(float)
    img += np.where(np.hypot(yy - CENTRE[0], xx - CENTRE[1]) < 20, 4000.0, 0.0)
    return rng, yy, xx, img


def _spot(img, yy, xx, y, x, amp, sigma=2.5):
    img += amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))


def polycrystal_spots(scale=TRUE_SCALE, seed=0):
    """Spots of the first five Au reflections at random angles, in Friedel pairs."""
    rng, yy, xx, img = _blank(seed)
    for _, g in fcc_reflections(AU_LATTICE_NM)[:5]:
        r = g / scale
        for _ in range(3):
            a, amp = rng.uniform(0, 2 * math.pi), rng.uniform(300, 800)
            for s in (1, -1):
                _spot(img, yy, xx, CENTRE[0] + s * r * math.sin(a),
                      CENTRE[1] + s * r * math.cos(a), amp)
    return img


def zone_001(scale=TRUE_SCALE):
    """[001] zone: 200 and 220 only, whose ratio (sqrt 2) 220/400 shares."""
    _, yy, xx, img = _blank(1)
    a = 1 / AU_LATTICE_NM / scale
    for h, k in [(2, 0), (0, 2), (-2, 0), (0, -2), (2, 2), (2, -2), (-2, 2), (-2, -2)]:
        _spot(img, yy, xx, CENTRE[0] + k * a, CENTRE[1] + h * a, 500)
    return img


def test_fcc_reflections_are_the_allowed_ones_in_order():
    hkl = [h for h, _ in fcc_reflections(AU_LATTICE_NM)[:6]]
    assert hkl == ["111", "200", "220", "311", "222", "400"]
    assert fcc_reflections(AU_LATTICE_NM)[0][1] == pytest.approx(4.247, abs=1e-3)


def test_nominal_scale_matches_hand_arithmetic():
    # 4.6155 um / (2.508 pm * 0.12 m) = 1.534e7 m^-1 = 0.01534 nm^-1 per pixel
    assert nominal_scale_inv_nm(4.6155e-6, 0.120, 200e3) == pytest.approx(0.01534, rel=2e-3)


def test_spots_give_the_scale_and_the_friedel_centre():
    fit = fit_reciprocal_scale(polycrystal_spots())
    assert fit.scale_inv_nm == pytest.approx(TRUE_SCALE, rel=2e-3)
    assert fit.centre_source.startswith("Friedel")
    assert fit.centre_rc == pytest.approx(CENTRE, abs=0.5)
    assert [m[0] for m in fit.matches][:3] == ["111", "200", "220"]
    assert not fit.ambiguous and fit.rms_relative < 0.005


def test_rings_give_the_scale():
    _, yy, xx, img = _blank(2)
    r = np.hypot(yy - CENTRE[0], xx - CENTRE[1])
    for _, g in fcc_reflections(AU_LATTICE_NM)[:4]:
        img += 60 * np.exp(-(r - g / TRUE_SCALE) ** 2 / (2 * 2.0 ** 2))
    fit = fit_reciprocal_scale(img, method="rings")
    assert fit.radii_source == "rings"
    assert fit.scale_inv_nm == pytest.approx(TRUE_SCALE, rel=3e-3)


def test_an_ambiguous_zone_is_refused_not_guessed():
    fit = fit_reciprocal_scale(zone_001())
    assert fit.scale_inv_nm is None and fit.ambiguous
    assert any("innermost" in n for n in fit.notes)


@pytest.mark.parametrize("kw", [{"innermost": "200"},
                                {"nominal_scale": nominal_scale_inv_nm(4.6155e-6, 0.12, 200e3)}])
def test_the_ambiguity_is_resolved_by_the_operator_or_the_nominal(kw):
    fit = fit_reciprocal_scale(zone_001(), **kw)
    assert fit.scale_inv_nm == pytest.approx(TRUE_SCALE, rel=3e-3)
    assert [m[0] for m in fit.matches] == ["200", "220"]


def test_a_nominal_that_cannot_separate_the_rivals_does_not_choose():
    # Halfway (in log) between the 200/220 and 220/400 answers: no clear winner.
    between = TRUE_SCALE * 2 ** 0.25
    fit = fit_reciprocal_scale(zone_001(), nominal_scale=between)
    assert fit.scale_inv_nm is None and fit.ambiguous


def test_an_empty_pattern_finds_nothing():
    _, _, _, img = _blank(3)
    fit = fit_reciprocal_scale(img)
    assert fit.scale_inv_nm is None


# --- the command ---------------------------------------------------------------------


def _fit(argv, ask=lambda _: "record"):
    from nimbus.tools.ed_calibration import main
    import nimbus.tools.ed_calibration_fit as mod

    real = mod.run
    mod.run = lambda args: real(args, ask=ask)
    try:
        return main(["fit", *argv])
    finally:
        mod.run = real


def test_a_npy_needs_the_camera_length_and_binning(tmp_path, capsys):
    path = tmp_path / "average_pattern.npy"
    np.save(path, polycrystal_spots())
    assert _fit([str(path), "--no-plot"]) == 2
    assert "camera length" in capsys.readouterr().out


def test_the_fit_is_printed_and_saved_but_not_recorded_without_record(tmp_path, capsys,
                                                                       monkeypatch):
    store = tmp_path / "ed_calibration.json"
    monkeypatch.setenv("NIMBUS_ED_CALIBRATION_FILE", str(store))
    path = tmp_path / "p.npy"
    np.save(path, polycrystal_spots())
    assert _fit([str(path), "--camera-length", "120mm", "--camera", "TVCAM_B",
                 "--binning", "1x1", "--illumination", "STEM", "--cm", "8000", "--no-plot"]) == 0
    out = capsys.readouterr().out
    assert "SCALE 0.017" in out and "nimbus ed-calibration add --camera TVCAM_B" in out
    assert "--cm 8000" in out
    assert not store.exists()
    saved = json.loads((tmp_path / "ed_calibration_fit.json").read_text())
    assert saved["fit"]["scale_inv_nm_per_px"] == pytest.approx(TRUE_SCALE, rel=2e-3)


def test_record_writes_the_entry_lookup_then_finds(tmp_path, monkeypatch):
    from nimbus.metadata.ed_calibration import lookup

    monkeypatch.setenv("NIMBUS_ED_CALIBRATION_FILE", str(tmp_path / "ed_calibration.json"))
    path = tmp_path / "p.npy"
    np.save(path, polycrystal_spots())
    assert _fit([str(path), "--camera-length", "120mm", "--camera", "TVCAM_B",
                 "--binning", "1x1", "--illumination", "STEM", "--cm", "8000", "--sensor-pitch", "4.6155e-6", "--high-tension",
                 "200e3", "--no-plot", "--record"]) == 0
    scale, source = lookup("TVCAM_B", 0.120, binning=(1, 1), illumination="STEM",
                           cm=0x8000, warn=False)
    assert scale == pytest.approx(TRUE_SCALE, rel=2e-3) and source == "calibration_file"


def test_record_needs_the_word(tmp_path, monkeypatch):
    store = tmp_path / "ed_calibration.json"
    monkeypatch.setenv("NIMBUS_ED_CALIBRATION_FILE", str(store))
    path = tmp_path / "p.npy"
    np.save(path, polycrystal_spots())
    assert _fit([str(path), "--camera-length", "120mm", "--camera", "TVCAM_B", "--binning",
                 "1x1", "--illumination", "STEM", "--cm", "8000", "--no-plot", "--record"], ask=lambda _: "yes") == 1
    assert not store.exists()


def test_an_ambiguous_fit_is_not_recorded(tmp_path, monkeypatch, capsys):
    store = tmp_path / "ed_calibration.json"
    monkeypatch.setenv("NIMBUS_ED_CALIBRATION_FILE", str(store))
    path = tmp_path / "p.npy"
    np.save(path, zone_001())
    assert _fit([str(path), "--camera-length", "120mm", "--camera", "TVCAM_B", "--binning",
                 "1x1", "--illumination", "STEM", "--cm", "8000", "--no-plot", "--record"]) == 1
    assert "--innermost" in capsys.readouterr().out and not store.exists()


# --- the archive now says what the patterns were taken at ------------------------------


@pytest.fixture
def run_dir(tmp_path):
    """Function-scoped: conftest's catalogue isolation is per test (see test_plot_4d)."""
    from nimbus.experiments.lut_4dstem import run_lut_4dstem
    from nimbus.microscopes.mock import DetectorMockMicroscope
    from nimbus.microscopes.specimen_sim import SpecimenPhantom

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.ed_calibrated = False      # the F200's shape: inputs recorded, no scale
    result = run_lut_4dstem(
        scope, sample_id="fkf-au-20261120-01", scan_shape=(4, 4), ed_exposure=0.05,
        survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
        data_root=tmp_path / "data", detector_settle_s=0.0)
    return result.directory


def test_a_lut_scan_archives_its_pattern_geometry(run_dir):
    from nimbus.tools.plot_4d import average_pattern

    d = average_pattern(run_dir)
    g = d["geometry"]
    assert g is not None and list(g["frame_shape"]) == list(d["frame_shape"])
    for key in ("camera_name", "camera_length_m", "sensor_pitch_m", "binning", "illumination",
                "high_tension_v", "exposure_s", "pixel_to_inv_nm"):
        assert key in g
    assert d["max"].shape == d["mean"].shape and (d["max"] >= d["mean"] - 1e-9).all()


def test_the_archive_geometry_is_used_and_a_contradiction_refused(run_dir, capsys):
    from nimbus.tools.plot_4d import average_pattern

    g = average_pattern(run_dir)["geometry"]
    assert g["camera_length_m"] == 1.5 and g["sensor_pitch_m"] == 4.6155e-6
    wrong = f"{int(round(g['camera_length_m'] * 1000)) + 50}mm"
    assert _fit([str(run_dir), "--camera-length", wrong, "--no-plot"]) == 2
    assert "the archive says" in capsys.readouterr().out


def test_the_figure_is_saved_beside_the_input(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "p.npy"
    np.save(path, polycrystal_spots())
    assert _fit([str(path), "--camera-length", "120mm", "--camera", "TVCAM_B",
                 "--binning", "1x1", "--illumination", "STEM", "--cm", "8000", "--no-show"]) == 0
    assert (tmp_path / "ed_calibration_fit.png").stat().st_size > 10_000


def test_a_npy_needs_the_cm(tmp_path, capsys):
    path = tmp_path / "p.npy"
    np.save(path, polycrystal_spots())
    assert _fit([str(path), "--camera-length", "120mm", "--camera", "TVCAM_B",
                 "--binning", "1x1", "--illumination", "STEM", "--no-plot"]) == 2
    assert "does not record the CM" in capsys.readouterr().out


def test_the_archive_cm_is_used_and_a_contradiction_refused(run_dir, capsys):
    """Scans before 2.2.1 carry no CM in their pattern geometry: the event's lens_cm is read."""
    from nimbus.tools.ed_calibration_fit import load_pattern

    _, ctx = load_pattern(run_dir)
    assert ctx["geometry"]["cm_dac"] == 0          # the mock column's CM
    assert _fit([str(run_dir), "--camera", "TVCAM_B", "--illumination", "STEM", "--cm", "8000",
                 "--no-plot"]) == 2
    assert "the archive says CM 0x0000 but --cm is 0x8000" in capsys.readouterr().out
