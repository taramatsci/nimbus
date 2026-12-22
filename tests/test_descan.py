"""Descan correction through quantEM (``nimbus correct-descan``).

The fitting is quantEM's; these check what nimbus adds: finding the run,
feeding quantEM the taken points, the two outputs, the record, and the
refusals. The tests that run quantEM skip where it is not installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from nimbus.processing import descan  # noqa: E402
from nimbus.processing.descan import (  # noqa: E402
    APPENDED_GROUP, CORRECTED_NAME, CUBE_DATA, CUBE_GROUP, DescanError, beam_positions,
    for_measurement, resolve_archive)

R, C, H, W = 6, 7, 48, 48
SLOPE = ((1.5, -0.3), (-0.2, 0.8))   # d(row)/d(r, c), d(col)/d(r, c), px per step


def _true(r: int, c: int) -> tuple[float, float]:
    return (22 + SLOPE[0][0] * r + SLOPE[0][1] * c, 20 + SLOPE[1][0] * r + SLOPE[1][1] * c)


def make_run(directory: Path, *, untaken: int = 2, complete: bool | None = True,
             empty_cube: bool = False, offset: float = 0.0) -> Path:
    """A run directory shaped like a nimbus 4D-STEM archive, with a known descan."""
    directory.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:H, 0:W]
    cube = np.zeros((R, C, H, W), np.uint16)
    done = np.ones((R, C), bool)
    for r in range(R):
        for c in range(C):
            cy, cx = _true(r, c)
            cube[r, c] = np.rint(offset + 4000 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2)
                                                      / 18.0))
    if untaken:
        done[-1, -untaken:] = False
        cube[-1, -untaken:] = 0
    if empty_cube:
        cube[:] = 0
    with h5py.File(directory / "acquisition.nxs", "w") as h:
        h.create_group("entry").attrs["NX_class"] = "NXentry"
        group = h.create_group(CUBE_GROUP)
        data = group.create_group("image_4d")
        data.attrs.update({"NX_class": "NXdata", "signal": "real"})
        data.create_dataset("real", data=cube, chunks=(1, 1, H, W), compression="gzip")
        data["axis_m"] = np.arange(R) * 2e-9
        data["axis_k"] = np.arange(C) * 2.5e-9
        group.create_group("acquisition")["points_done"] = done
        h["entry/notes"] = "kept"
        h["entry/alias"] = h5py.SoftLink("/entry/notes")
    if complete is not None:
        (directory / "run.json").write_text(json.dumps(
            {"run_id": directory.name, "complete": complete}))
    return directory


# --- no quantEM needed --------------------------------------------------------


def test_resolves_a_directory_an_archive_and_a_run_id(tmp_path):
    run = make_run(tmp_path / "root" / "sample-a" / "run-1")
    archive = run / "acquisition.nxs"
    assert resolve_archive(run) == archive
    assert resolve_archive(archive) == archive
    assert resolve_archive("run-1", root=tmp_path / "root") == archive


def test_a_run_id_found_twice_is_refused(tmp_path):
    make_run(tmp_path / "root" / "a" / "run-1")
    make_run(tmp_path / "root" / "b" / "run-1")
    with pytest.raises(FileNotFoundError, match="matches 2 archives"):
        resolve_archive("run-1", root=tmp_path / "root")


def test_an_unknown_run_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no run"):
        resolve_archive("run-x", root=tmp_path)
    with pytest.raises(FileNotFoundError, match="no archive"):
        resolve_archive(tmp_path / "nothing.nxs")


def test_without_quantem_the_error_says_how_to_install(tmp_path, monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):
        if name.startswith("quantem"):
            raise ImportError("No module named 'quantem'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match=r"nimbus\[quantem\]"):
        descan.correct_descan(make_run(tmp_path / "run-1"))


def test_bad_options_are_refused_before_reading(tmp_path):
    with pytest.raises(ValueError, match="fit must be"):
        descan.correct_descan(tmp_path, fit="spline")
    with pytest.raises(ValueError, match="output must be"):
        descan.correct_descan(tmp_path, output="replace")
    with pytest.raises(ValueError, match="out_path is for"):
        descan.correct_descan(tmp_path, output="append", out_path=tmp_path / "x.nxs")


def test_the_command_is_registered():
    from nimbus.tools.__main__ import COMMANDS

    assert COMMANDS["correct-descan"][0] == "nimbus.tools.correct_descan"


def test_cli_refuses_a_missing_run(tmp_path, capsys):
    from nimbus.tools.correct_descan import main

    assert main([str(tmp_path / "nothing.nxs")]) == 2
    assert "refused: no archive" in capsys.readouterr().err


def test_the_background_comes_off_for_measuring_only():
    block = np.full((2, 20, 20), 300.0, np.float32)
    block[:, 5, 7] += 1000
    block[1, 15, 15] += 20                               # faint: under 5 % of the peak
    shown = for_measurement(block)
    assert shown[0].sum() == 1000 and shown[1, 15, 15] == 0
    assert np.array_equal(for_measurement(block, "none"), block)
    assert block[0, 0, 0] == 300                         # the input is not altered
    with pytest.raises(ValueError, match="background must be"):
        for_measurement(block, "mean")


def test_the_brightest_spot_is_found_and_centred_saturated_or_not():
    yy, xx = np.mgrid[0:96, 0:96]
    block = np.full((3, 96, 96), 200.0, np.float32)
    block[0] += 3000 * (np.hypot(yy - 40.3, xx - 61.7) < 8)            # flat-topped disc
    block[1] += 3000 * np.exp(-((yy - 70.0) ** 2 + (xx - 20.5) ** 2) / 10)
    block[1, 5, 5] = 9000                                               # one hot pixel
    block[2] = 0                                                        # empty
    found = beam_positions(block)
    assert np.allclose(found[0], (40.3, 61.7), atol=0.3)
    assert np.allclose(found[1], (70.0, 20.5), atol=0.3)
    assert np.isnan(found[2]).all()


# --- with quantEM -------------------------------------------------------------


@pytest.fixture
def quantem():
    pytest.importorskip("torch")
    pytest.importorskip("quantem.diffractive_imaging.origin_models")


def _centres(cube: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[0:cube.shape[-2], 0:cube.shape[-1]]
    flat = cube.reshape(-1, cube.shape[-2], cube.shape[-1]).astype(float)
    sums = flat.sum(axis=(1, 2))
    keep = sums > 0
    return np.stack([(flat[keep] * yy).sum((1, 2)) / sums[keep],
                     (flat[keep] * xx).sum((1, 2)) / sums[keep]], 1)


def test_new_file_recovers_the_plane_and_centres_every_pattern(tmp_path, quantem):
    run = make_run(tmp_path / "run-1")
    result = descan.correct_descan(run, block_bytes=3 * H * W * 4)   # several blocks a row
    assert result.output == run / CORRECTED_NAME and result.mode == "new"
    assert result.points == R * C - 2
    assert np.allclose(result.plane["px_per_step"],
                       [SLOPE[0][0], SLOPE[0][1], SLOPE[1][0], SLOPE[1][1]], atol=0.01)
    assert np.allclose(result.plane["px_per_nm"][0], SLOPE[0][0] / 2.0, atol=0.01)
    assert result.residual_max_px < 0.05
    with h5py.File(result.output) as h:
        cube = h[CUBE_DATA][()]
        assert cube.dtype == np.float32 and cube.shape == (R, C, H, W)
        assert not cube[-1, -2:].any()                       # untaken stays empty
        centres = _centres(cube)
        assert np.ptp(centres, axis=0).max() < 0.05
        assert np.allclose(centres.mean(0), result.target_px, atol=0.05)
        # the rest of the archive came along, links included
        assert h["entry/notes"][()] == b"kept"
        assert isinstance(h.get("entry/alias", getlink=True), h5py.SoftLink)
        assert f"{CUBE_GROUP}/acquisition/points_done" in h
        record = json.loads(h[f"{CUBE_GROUP}/descan_correction/details/record"][()])
        assert h[f"{CUBE_GROUP}/descan_correction"].attrs["NX_class"] == "NXprocess"
    assert record["program"]["name"] == "quantem" and record["fit"] == "plane"
    assert record["source_sha256"] and record["notes"] == [descan.WRAP_NOTE]
    assert record["method"] == "com" and record["background"] == "median"
    assert record["check"]["verdict"] == "removed" and result.check["after_px"][0] < 0.5
    with h5py.File(run / "acquisition.nxs") as h:          # the raw archive untouched
        assert h[CUBE_DATA].dtype == np.uint16 and APPENDED_GROUP not in h


def test_append_puts_the_corrected_cube_beside_the_raw_one(tmp_path, quantem):
    run = make_run(tmp_path / "run-1")
    archive = run / "acquisition.nxs"
    with h5py.File(archive) as h:
        raw = h[CUBE_DATA][()]
    result = descan.correct_descan(run, output="append", dtype="uint16", target_px=(24, 24))
    assert result.output == archive and not (run / CORRECTED_NAME).exists()
    with h5py.File(archive) as h:
        assert np.array_equal(h[CUBE_DATA][()], raw)
        corrected = h[result.dataset][()]
        assert corrected.dtype == np.uint16
        assert np.allclose(_centres(corrected), (24, 24), atol=0.1)
        assert "axis_m" in h[f"{APPENDED_GROUP}/image_4d"]
        assert "descan_correction" in h[APPENDED_GROUP]
    with pytest.raises(DescanError, match="already holds a corrected cube"):
        descan.correct_descan(run, output="append")
    again = descan.correct_descan(run, output="append", overwrite=True, fit="constant")
    assert again.fit == "constant"


def test_an_existing_corrected_file_is_not_replaced_without_overwrite(tmp_path, quantem):
    run = make_run(tmp_path / "run-1")
    descan.correct_descan(run)
    with pytest.raises(DescanError, match="exists"):
        descan.correct_descan(run)
    assert descan.correct_descan(run, overwrite=True, fit="parabola").fit == "parabola"


def test_a_residual_over_the_limit_writes_nothing(tmp_path, quantem):
    run = make_run(tmp_path / "run-1")
    with h5py.File(run / "acquisition.nxs", "r+") as h:      # one pattern off the plane
        frame = h[CUBE_DATA][2, 3]
        h[CUBE_DATA][2, 3] = np.roll(frame, 6, axis=0)
    with pytest.raises(DescanError, match="from the plane fit"):
        descan.correct_descan(run, max_residual_px=1.0)
    assert not (run / CORRECTED_NAME).exists()
    assert not list(run.glob("*.partial"))


def test_an_incomplete_or_empty_run_is_refused(tmp_path, quantem):
    with pytest.raises(DescanError, match="did not complete"):
        descan.correct_descan(make_run(tmp_path / "run-1", complete=False))
    with pytest.raises(DescanError, match="too few"):
        descan.correct_descan(make_run(tmp_path / "run-2", empty_cube=True))


def test_background_left_in_is_caught_by_the_check(tmp_path, quantem):
    run = make_run(tmp_path / "run-1", offset=300.0)
    bad = descan.correct_descan(run, background="none")
    assert bad.check["verdict"] == "NOT removed"
    assert abs(bad.plane["px_per_step"][0]) < 0.5 * SLOPE[0][0]          # under-measured
    assert descan.BACKGROUND_NOTE in bad.record["notes"]
    good = descan.correct_descan(run, overwrite=True)
    assert good.check["verdict"] == "removed"
    assert np.allclose(good.plane["px_per_step"][0], SLOPE[0][0], atol=0.05)


def test_the_brightest_spot_method(tmp_path, quantem):
    run = make_run(tmp_path / "run-1", offset=300.0)
    result = descan.correct_descan(run, method="brightest", fit="parabola")
    assert result.check["verdict"] == "removed" and result.check["independent"] is False
    assert result.record["background"] is None and result.method == "brightest"
    with h5py.File(result.output) as h:
        details = h[f"{CUBE_GROUP}/descan_correction/details"]
        assert details["beam_before_px"].shape == (R, C, 2)
        assert details["beam_after_px"].shape == (R, C, 2)
    assert "brightest spot" in result.summary()


def test_cli_exits_1_when_the_descan_is_not_removed(tmp_path, quantem, capsys):
    from nimbus.tools.correct_descan import main

    run = make_run(tmp_path / "run-1", offset=300.0)
    assert main([str(run), "--background", "none"]) == 1
    assert "still moves" in capsys.readouterr().err
    assert main([str(run), "--overwrite", "--method", "brightest"]) == 0


def test_cli_writes_and_prints_the_record(tmp_path, quantem, capsys):
    from nimbus.tools.correct_descan import main

    run = make_run(tmp_path / "root" / "s" / "run-7")
    assert main(["run-7", "--root", str(tmp_path / "root"), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["fit"] == "plane" and printed["output"] == str(run / CORRECTED_NAME)
    assert main([str(run), "--append", "--fit", "parabola"]) == 0
    assert "parabola fit" in capsys.readouterr().out
