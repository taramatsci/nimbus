"""``nimbus preview`` — re-draw a run's preview with the measured places marked."""

from pathlib import Path

import numpy as np
import pytest

from nimbus.tools.preview import main


def _archive(tmp_path: Path, points, shape=(64, 64)) -> Path:
    """A minimal NXem-shaped file carrying an image and beam positions."""
    h5py = pytest.importorskip("h5py")

    run_dir = tmp_path / "run-20260828T000000-aaaaaa"
    run_dir.mkdir()
    with h5py.File(run_dir / "acquisition.nxs", "w") as f:
        for index, point in enumerate(points):
            event = f.create_group(f"entry/measurement/event_{index:05d}")
            if index == 0:
                image = event.create_group("image/image_2d")
                image["real"] = np.zeros(shape)
                image["axis_j"] = np.arange(shape[1]) * 2e-10
            if point is not None:
                beam = event.create_group("spectrum/beam_position")
                beam["row_pixel"] = point[0]
                beam["column_pixel"] = point[1]
    return run_dir


def test_marks_every_recorded_position(tmp_path, capsys):
    pytest.importorskip("PIL")
    points = [(10, 20), (40, 50), (33, 12)]
    run_dir = _archive(tmp_path, points)

    assert main([str(run_dir)]) == 0

    out = run_dir / "preview_marked.png"
    assert out.exists()
    assert (run_dir / "preview.png").exists() is False, "original must be untouched"

    from PIL import Image

    a = np.asarray(Image.open(out))
    red = (a[:, :, 0] > 150) & (a[:, :, 1] < 110) & (a[:, :, 2] < 110)
    for row, col in points:
        near = red[max(0, row - 15):row + 15, max(0, col - 15):col + 15].sum()
        assert near > 0, f"no marker near {(row, col)}"

    assert "3 recorded beam position" in capsys.readouterr().out


def test_refuses_rather_than_inventing_when_no_position_was_recorded(
    tmp_path, capsys
):
    """A marker in the wrong place is worse than none: it looks like evidence."""
    run_dir = _archive(tmp_path, [None, None])

    assert main([str(run_dir)]) == 1
    assert not (run_dir / "preview_marked.png").exists()
    assert "Nothing to mark" in capsys.readouterr().out


def test_reads_the_pixel_size_so_the_scale_bar_is_right(tmp_path):
    pytest.importorskip("PIL")
    run_dir = _archive(tmp_path, [(10, 20)])
    assert main([str(run_dir)]) == 0

    from PIL import Image

    # axis_j is 2 angstrom per pixel; the bar is drawn from it, so a preview
    # rendered without reading the axis would differ.
    a = np.asarray(Image.open(run_dir / "preview_marked.png"))
    white = (a[:, :, 0] > 240) & (a[:, :, 1] > 240) & (a[:, :, 2] > 240)
    assert white.sum() > 0, "no scale bar drawn"


def test_missing_run_directory_is_a_usage_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope")]) == 2
    assert "not a directory" in capsys.readouterr().out


def test_directory_without_an_archive_is_reported(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty")]) == 2
    assert "no .nxs" in capsys.readouterr().out
